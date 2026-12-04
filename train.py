"""Week 5: one-time frozen test evaluation, final figures, and reporting.

The Week 4 checkpoint is loaded, hashed, and evaluated on the test split exactly
once.  The test split was never touched in Weeks 1-4, so this script is the only
place that reads it.  A receipt is written next to the metrics; re-running the
evaluation requires ``--force``.

Stages
------
evaluate  load the frozen checkpoint, score the test split with the Week 4
          five-view TTA, apply the validation-fitted temperature, export
          per-image predictions, and write ``reports/week5/final_metrics.json``
figures   draw the final confusion matrix, per-class bars, reliability diagram,
          referral curve, and Grad-CAM examples from those frozen outputs
report    assemble ``reports/week5/week5_report.md`` from the metrics JSON

The prediction contract (RGB, 224x224 squash resize, ImageNet normalisation)
matches Weeks 2-4.  ``src/predict.py`` reuses the same functions, so the demo
path cannot drift from the evaluated path.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import LABEL_TO_INDEX, load_manifest, select
from evaluate import compute_metrics, plot_confusion, plot_per_class
from losses import expected_calibration_error, negative_log_likelihood, softmax
from models import (LABELS, backbone_label, build_model, configure_trainable,
                    counts)

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageEnhance

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
STAGES = ("evaluate", "figures", "report")
DISEASE_LABELS = ("Bumblefoot", "Fowlpox", "coryza", "crd")


# --- plumbing ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="evaluate", choices=(*STAGES, "all"))
    parser.add_argument("--config", type=Path, default=Path("configs/week5.json"))
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Override data.data_root (dataset lives outside this repo)")
    parser.add_argument("--force", action="store_true",
                        help="Allow a second test evaluation (breaks the one-shot rule)")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Missing config {path}")
    return json.loads(path.read_text())


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def file_sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --- model and transforms ------------------------------------------------------

class ManifestDataset(torch.utils.data.Dataset):
    def __init__(self, frame: pd.DataFrame, root: Path, transform) -> None:
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.root / self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(self.labels[index]), index


def eval_transform(size: int):
    return T.Compose([T.Resize((size, size), antialias=True),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def make_loader(frame: pd.DataFrame, root: Path, transform, batch_size: int = 128):
    return torch.utils.data.DataLoader(
        ManifestDataset(frame, root, transform), batch_size=batch_size,
        shuffle=False, num_workers=0, drop_last=False)


@torch.inference_mode()
def predict_logits(model: nn.Module, loader, device: torch.device) -> np.ndarray:
    model.eval()
    logits = np.zeros((len(loader.dataset), len(LABELS)), dtype=float)
    for images, _, indices in loader:
        logits[indices.numpy()] = model(images.to(device)).cpu().numpy()
    return logits


def load_checkpoint(path: Path, device: torch.device,
                    expected_sha256: str | None = None):
    if not path.exists():
        raise SystemExit(
            f"Missing checkpoint {path}. It ships with this repository; "
            "restore models/w4_ce_class_weighted.pt.")
    digest = file_sha256(path)
    if expected_sha256 and digest != expected_sha256:
        raise SystemExit(
            f"Checkpoint hash mismatch.\n  expected {expected_sha256}\n  found    {digest}\n"
            "Refusing to evaluate an artifact that is not the frozen Week 4 model.")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(payload["backbone"], len(LABELS), pretrained=False,
                        dropout=float(payload["config"].get("dropout", 0.2)))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, payload, digest


def pil_view(name: str):
    if name == "identity":
        return lambda image: image
    if name == "hflip":
        return lambda image: image.transpose(Image.FLIP_LEFT_RIGHT)
    if name == "bright_up":
        return lambda image: ImageEnhance.Brightness(image).enhance(1.20)
    if name == "bright_down":
        return lambda image: ImageEnhance.Brightness(image).enhance(0.80)
    if name == "zoom_in":
        return lambda image: image.crop((int(image.width * 0.07),
                                         int(image.height * 0.07),
                                         int(image.width * 0.93),
                                         int(image.height * 0.93))).resize(
            (image.width, image.height), Image.Resampling.BILINEAR)
    raise ValueError(f"Unknown view {name!r}")


def view_probabilities(model, frame: pd.DataFrame, root: Path, size: int,
                       device: torch.device, views: list[str]) -> dict[str, np.ndarray]:
    probabilities = {}
    base = eval_transform(size)
    for name in views:
        transform = T.Compose([
            T.Lambda(lambda image, fn=pil_view(name): fn(image)), base])
        probabilities[name] = softmax(predict_logits(
            model, make_loader(frame, root, transform), device))
    return probabilities


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature-scale an already-averaged predictive distribution.

    ``p ** (1/T)`` is the temperature transform of a categorical distribution;
    renormalising leaves the argmax unchanged, so only confidences move.
    """
    scaled = np.clip(probabilities, 1e-12, 1.0) ** (1.0 / max(temperature, 1e-6))
    return scaled / scaled.sum(axis=1, keepdims=True)


# --- metrics helpers -----------------------------------------------------------

def disease_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for label in DISEASE_LABELS:
        index = LABELS.index(label)
        mask = y_true == index
        if mask.any():
            recalls.append(float((y_pred[mask] == index).mean()))
    return float(np.mean(recalls))


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric, n_boot: int,
                 seed: int) -> list[float | None]:
    if n_boot <= 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(y_true), len(y_true))
        values.append(metric(y_true[index], y_pred[index]))
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def evaluate_predictions(frame: pd.DataFrame, probabilities: np.ndarray,
                         calibrated: np.ndarray, n_boot: int, seed: int,
                         threshold: float) -> dict:
    names = np.array(LABELS, dtype=object)
    y_true = frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)
    y_pred = probabilities.argmax(axis=1)
    y_pred_cal = calibrated.argmax(axis=1)
    if not np.array_equal(y_pred, y_pred_cal):
        raise RuntimeError("Temperature scaling changed the argmax; aborting.")

    metrics = compute_metrics(names[y_true], names[y_pred], list(LABELS),
                              n_boot=n_boot, seed=seed)
    clean_mask = ~frame["in_cross_split_cluster"].to_numpy(dtype=bool)
    clean = compute_metrics(names[y_true][clean_mask], names[y_pred][clean_mask],
                            list(LABELS), n_boot=n_boot, seed=seed)

    confidence = calibrated.max(axis=1)
    referral = confidence < threshold
    retained = ~referral
    disease_true = np.isin(y_true, [LABELS.index(l) for l in DISEASE_LABELS])
    false_negatives = disease_true & (y_pred == LABELS.index("Healthy"))
    errors = y_pred != y_true
    raw_confidence = probabilities.max(axis=1)
    raw_referral = raw_confidence < threshold

    ece_before, table_before = expected_calibration_error(probabilities, y_true)
    ece_after, table_after = expected_calibration_error(calibrated, y_true)
    ci_recall = bootstrap_ci(y_true, y_pred, disease_recall, n_boot, seed)

    curve = []
    for value in np.round(np.arange(0.30, 0.91, 0.05), 2):
        keep = confidence >= value
        if not keep.any():
            continue
        curve.append({
            "threshold": float(value),
            "coverage": float(keep.mean()),
            "accuracy_retained": float((y_pred[keep] == y_true[keep]).mean()),
            "disease_recall_retained": disease_recall(y_true[keep], y_pred[keep]),
            "errors_flagged": float(((~keep) & errors).sum() / max(errors.sum(), 1)),
        })

    pairs = (pd.DataFrame({"true": names[y_true], "pred": names[y_pred]})
             .query("true != pred").value_counts().reset_index(name="count"))
    errors_table = pd.DataFrame({
        "path": frame["path"].to_numpy(),
        "y_true": names[y_true],
        "y_pred": names[y_pred],
        "confidence": calibrated.max(axis=1),
        "referral": referral,
        "in_cross_split_cluster": frame["in_cross_split_cluster"].to_numpy(),
    })[errors].sort_values("confidence", ascending=False)

    return {
        "metrics": metrics,
        "clean": clean,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "nll_before": negative_log_likelihood(probabilities, y_true),
        "nll_after": negative_log_likelihood(calibrated, y_true),
        "reliability_before": table_before,
        "reliability_after": table_after,
        "disease_recall_ci95": ci_recall,
        "referral": {
            "threshold": threshold,
            "n_referred": int(referral.sum()),
            "referral_rate": float(referral.mean()),
            "coverage": float(retained.mean()),
            "accuracy_retained": float((y_pred[retained] == y_true[retained]).mean()),
            "disease_recall_retained": disease_recall(y_true[retained], y_pred[retained]),
            "errors_caught": int((referral & errors).sum()),
            "errors_total": int(errors.sum()),
            "false_negatives_caught": int((referral & false_negatives).sum()),
            "false_negatives_total": int(false_negatives.sum()),
            "uncalibrated_sensitivity": {
                "n_referred": int(raw_referral.sum()),
                "errors_caught": int((raw_referral & errors).sum()),
                "accuracy_retained": float(
                    (y_pred[~raw_referral] == y_true[~raw_referral]).mean()),
            },
            "curve": curve,
        },
        "n_errors": int(errors.sum()),
        "n_disease_errors": int((errors & disease_true).sum()),
        "n_false_negatives": int(false_negatives.sum()),
        "n_healthy_called_disease": int(((y_true == LABELS.index("Healthy"))
                                         & errors).sum()),
        "confusion_pairs": pairs.to_dict(orient="records"),
        "errors_table": errors_table,
        "y_true": y_true,
        "y_pred": y_pred,
        "confidence": confidence,
        "referral_flags": referral,
    }


# --- stages --------------------------------------------------------------------

def stage_evaluate(ctx: dict) -> dict:
    cfg, out_dir, root = ctx["cfg"], ctx["out_dir"], ctx["root"]
    device, model = ctx["device"], ctx["model"]
    receipt_path = out_dir / "evaluation_receipt.json"
    metrics_path = out_dir / "final_metrics.json"
    if (receipt_path.exists() or metrics_path.exists()) and not ctx["force"]:
        raise SystemExit(
            f"Test evaluation already recorded in {out_dir}.\n"
            "The test split is scored once. Use --force only if you deliberately "
            "invalidate the frozen result and will report both runs.")

    frame = select(ctx["manifest"], cfg["test"]["split"])
    if frame.empty:
        raise SystemExit("Test split is empty; check reports/week2/manifest.csv")
    size = int(cfg["model"]["img_size"])
    views = list(cfg["test"]["tta_views"])
    threshold = float(cfg["test"]["referral_threshold"])
    started = iso_now()
    print(f"[evaluate] test split {len(frame)} images, {len(views)}-view TTA",
          flush=True)

    base = eval_transform(size)
    clean_probs = softmax(predict_logits(
        model, make_loader(frame, root, base), device))
    view_probs = view_probabilities(model, frame, root, size, device, views)
    tta_probs = np.mean([view_probs[name] for name in views], axis=0)

    temperature = float(cfg["model"]["temperature"])
    calibrated = apply_temperature(tta_probs, temperature)
    result = evaluate_predictions(
        frame, tta_probs, calibrated, int(cfg["data"].get("bootstrap", 1000)),
        int(cfg["data"].get("seed", 42)), threshold)

    # Per-image export.  Both the uncalibrated TTA confidence and the calibrated
    # confidence are stored so the referral rule is reproducible.
    predictions = pd.DataFrame({
        "path": frame["path"].to_numpy(),
        "in_cross_split_cluster": frame["in_cross_split_cluster"].to_numpy(),
        "y_true": frame["label"].to_numpy(),
        "y_pred": [LABELS[i] for i in result["y_pred"]],
        "confidence": tta_probs.max(axis=1),
        "calibrated_confidence": result["confidence"],
        "referral": result["referral_flags"],
        "correct": result["y_pred"] == result["y_true"],
    })
    for index, label in enumerate(LABELS):
        predictions[f"p_{label}"] = tta_probs[:, index]
        predictions[f"p_cal_{label}"] = calibrated[:, index]
    predictions.to_csv(out_dir / "predictions" / "test_predictions.csv", index=False)
    result["errors_table"].to_csv(out_dir / "error_analysis.csv", index=False)
    pd.DataFrame(result["confusion_pairs"]).to_csv(
        out_dir / "confusion_pairs.csv", index=False)
    pd.DataFrame(result["referral"]["curve"]).to_csv(
        out_dir / "referral_curve.csv", index=False)
    pd.DataFrame(result["reliability_before"]).to_csv(
        out_dir / "reliability_before.csv", index=False)
    pd.DataFrame(result["reliability_after"]).to_csv(
        out_dir / "reliability_after.csv", index=False)

    metrics = result["metrics"]
    clean = result["clean"]
    # Restore the Week 4 trainability pattern so the parameter counts describe
    # the fine-tune (final block + head) rather than a fully unfrozen model.
    configure_trainable(model, ctx["payload"]["backbone"],
                        ctx["payload"]["config"].get("unfreeze", "last_block"))
    summary = {
        "week": 5,
        "protocol": {
            "name": "one-time frozen test evaluation",
            "test_split_scored_once": True,
            "test_images": int(len(frame)),
            "clean_test_images": int((~frame["in_cross_split_cluster"]).sum()),
            "leakage_test_images": int(frame["in_cross_split_cluster"].sum()),
            "selection_source": "Week 4 validation macro F1 (no test peeking)",
            "inference": f"{len(views)}-view TTA: {', '.join(views)}",
            "calibration": "Week 4 validation-fitted temperature applied to the "
                           "averaged predictive distribution",
            "bootstrap_resamples": int(cfg["data"].get("bootstrap", 1000)),
            "evaluated_at_utc": started,
        },
        "model": {
            "tag": cfg["model"]["tag"],
            "name": backbone_label(ctx["payload"]["backbone"]),
            "backbone": ctx["payload"]["backbone"],
            "img_size": size,
            "parameters": counts(model),
            "checkpoint": str(cfg["model"]["checkpoint"]),
            "checkpoint_sha256": ctx["checkpoint_sha256"],
            "training_seed": int(ctx["payload"]["config"].get("seed", 123)),
            "best_epoch": int(ctx["payload"].get("best_epoch", 0)),
            "val_macro_f1": float(ctx["payload"].get("val_macro_f1", float("nan"))),
            "temperature": temperature,
            "temperature_source": "Week 4 validation cross-fitted mean 1.298 "
                                  "(full-fit 1.302)",
        },
        "test": {
            "n": metrics["n"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "macro_f1_ci95": metrics["macro_f1_ci95"],
            "weighted_f1": metrics["weighted_f1"],
            "disease_recall_macro": metrics["disease_recall_macro"],
            "disease_recall_ci95": result["disease_recall_ci95"],
            "healthy_precision": metrics["healthy_precision"],
            "per_class": metrics["per_class"],
            "confusion_matrix": metrics["confusion_matrix"],
            "ece": result["ece_after"],
            "ece_before_temperature": result["ece_before"],
            "nll": result["nll_after"],
            "nll_before_temperature": result["nll_before"],
            "mean_confidence": float(result["confidence"].mean()),
        },
        "duplicate_free_sensitivity": {
            "n": clean["n"],
            "macro_f1": clean["macro_f1"],
            "macro_f1_ci95": clean["macro_f1_ci95"],
            "accuracy": clean["accuracy"],
            "disease_recall_macro": clean["disease_recall_macro"],
            "delta_macro_f1_full_minus_clean":
                float(metrics["macro_f1"] - clean["macro_f1"]),
            "per_class": clean["per_class"],
        },
        "no_tta_sensitivity": {
            "macro_f1": float(compute_metrics(
                np.array(LABELS, dtype=object)[result["y_true"]],
                np.array(LABELS, dtype=object)[clean_probs.argmax(axis=1)],
                list(LABELS), n_boot=0)["macro_f1"]),
            "prediction_agreement_with_tta":
                float((clean_probs.argmax(axis=1) == result["y_pred"]).mean()),
        },
        "calibration": {
            "temperature": temperature,
            "ece_before": result["ece_before"],
            "ece_after": result["ece_after"],
            "nll_before": result["nll_before"],
            "nll_after": result["nll_after"],
            "mean_confidence_before": float(tta_probs.max(axis=1).mean()),
            "mean_confidence_after": float(result["confidence"].mean()),
            "reliability_before": result["reliability_before"],
            "reliability_after": result["reliability_after"],
        },
        "referral": {key: value for key, value in result["referral"].items()
                     if key != "curve"},
        "errors": {
            "n_errors": result["n_errors"],
            "error_rate": float(result["n_errors"] / len(frame)),
            "n_disease_errors": result["n_disease_errors"],
            "n_false_negatives": result["n_false_negatives"],
            "n_healthy_called_disease": result["n_healthy_called_disease"],
            "confusion_pairs": result["confusion_pairs"],
        },
        "figures": {},
        "reproduce": "python src/week5.py --stage evaluate --data-root <dataset>",
        "validation_only": False,
        "test_split_used": True,
    }
    metrics_path.write_text(json.dumps(summary, indent=2))
    receipt = {
        "evaluated_at_utc": started,
        "stage": "evaluate",
        "checkpoint": str(cfg["model"]["checkpoint"]),
        "checkpoint_sha256": ctx["checkpoint_sha256"],
        "manifest": str(cfg["data"]["manifest"]),
        "manifest_sha256": file_sha256(cfg["data"]["manifest"]),
        "config_sha256": file_sha256(ctx["config_path"]),
        "test_images": int(len(frame)),
        "command": " ".join(sys.argv),
        "device": str(device),
        "torch": torch.__version__,
        "note": "One-shot evaluation. Do not tune on these numbers.",
    }
    receipt_path.write_text(json.dumps(receipt, indent=2))

    print(f"  macro F1 {metrics['macro_f1']:.3f} "
          f"[{metrics['macro_f1_ci95'][0]:.3f}, {metrics['macro_f1_ci95'][1]:.3f}]"
          f" | accuracy {metrics['accuracy']:.3f}", flush=True)
    print(f"  disease recall {metrics['disease_recall_macro']:.3f} "
          f"| Healthy precision {metrics['healthy_precision']:.3f}", flush=True)
    print(f"  ECE {result['ece_after']:.3f} | referrals "
          f"{result['referral']['n_referred']}/{len(frame)}", flush=True)
    return summary


def denormalise(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    array = array * np.array(STD) + np.array(MEAN)
    return np.clip(array, 0.0, 1.0)


def gradcam(model: nn.Module, image: torch.Tensor, target: int,
            layer: nn.Module) -> np.ndarray:
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inputs, output):
        activations["value"] = output

    def backward_hook(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    handle_f = layer.register_forward_hook(forward_hook)
    handle_b = layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image)
        logits[0, target].backward()
    finally:
        handle_f.remove()
        handle_b.remove()

    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations["value"]).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(
        cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / cam.clamp_min(1e-8).max()).detach().cpu().numpy()


def plot_gradcam(entries: list[dict], model, root: Path, size: int,
                 device: torch.device, path: Path, columns: int = 5) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not entries:
        return
    rows = int(math.ceil(len(entries) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.9 * columns, 3.2 * rows),
                             squeeze=False)
    transform = eval_transform(size)
    layer = model.features[-1]
    for ax in axes.ravel():
        ax.axis("off")
    for ax, entry in zip(axes.ravel(), entries):
        with Image.open(root / entry["path"]) as image:
            tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
        cam = gradcam(model, tensor, int(entry["target"]), layer)
        ax.imshow(denormalise(tensor[0]))
        ax.imshow(cam, cmap="jet", alpha=0.45)
        ax.set_title(f"true {entry['true']} / pred {entry['pred']}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Grad-CAM on the frozen test split", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_reliability(calibration: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", label="perfect")
    for key, label, color in (("reliability_before", "TTA, uncalibrated", "#3b6ea5"),
                              ("reliability_after", "temperature-scaled", "#e08a3c")):
        rows = [row for row in calibration[key] if row["count"]]
        ax.scatter([row["mean_confidence"] for row in rows],
                   [row["accuracy"] for row in rows], s=42, color=color,
                   label=label, zorder=3)
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_title("Reliability on the test split")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_referral(curve: pd.DataFrame, threshold: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.plot(curve["threshold"], curve["coverage"], marker="o",
            color="#3b6ea5", label="coverage (not referred)")
    ax.plot(curve["threshold"], curve["accuracy_retained"], marker="s",
            color="#4c9f70", label="accuracy on retained")
    ax.plot(curve["threshold"], curve["disease_recall_retained"], marker="^",
            color="#e08a3c", label="disease recall on retained")
    ax.axvline(threshold, color="#444444", linestyle="--", linewidth=1)
    ax.text(threshold + 0.01, 0.05, f"deployed = {threshold:.2f}", fontsize=8)
    ax.set_xlabel("Referral confidence threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Referral trade-off on the test split (descriptive)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def stage_figures(ctx: dict) -> None:
    cfg, out_dir, root = ctx["cfg"], ctx["out_dir"], ctx["root"]
    metrics = json.loads((out_dir / "final_metrics.json").read_text())
    predictions = pd.read_csv(out_dir / "predictions" / "test_predictions.csv")
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    plot_confusion(metrics["test"], list(LABELS),
                   figures / "confusion_matrix.png",
                   f"Frozen model — test split (n={metrics['test']['n']})")
    plot_per_class({f"Test, n={metrics['test']['n']}": metrics["test"]["per_class"]},
                   list(LABELS), figures / "per_class_metrics.png",
                   title="Per-class performance on the frozen test split")
    plot_reliability(metrics["calibration"], figures / "reliability.png")
    plot_referral(pd.read_csv(out_dir / "referral_curve.csv"),
                  float(metrics["referral"]["threshold"]),
                  figures / "referral_curve.png")

    # Two correct examples per class, then the most confident errors.
    entries, used = [], set()
    for label in LABELS:
        subset = predictions[(predictions["y_true"] == label)
                             & (predictions["y_pred"] == label)
                             & predictions["correct"]].head(
            int(cfg["figures"]["gradcam_correct_per_class"]))
        for row in subset.itertuples():
            entries.append({"path": row.path, "true": row.y_true,
                            "pred": row.y_pred, "target": LABELS.index(row.y_pred)})
            used.add(row.path)
    errors = predictions[~predictions["correct"]].sort_values(
        "calibrated_confidence", ascending=False)
    for row in errors.head(int(cfg["figures"]["gradcam_errors"])).itertuples():
        entries.append({"path": row.path, "true": row.y_true, "pred": row.y_pred,
                        "target": LABELS.index(row.y_pred)})
    plot_gradcam(entries, ctx["model"], root, int(cfg["model"]["img_size"]),
                 ctx["device"], figures / "gradcam.png", columns=5)

    metrics["figures"] = {
        "confusion_matrix": "reports/week5/figures/confusion_matrix.png",
        "per_class_metrics": "reports/week5/figures/per_class_metrics.png",
        "reliability": "reports/week5/figures/reliability.png",
        "referral_curve": "reports/week5/figures/referral_curve.png",
        "gradcam": "reports/week5/figures/gradcam.png",
    }
    (out_dir / "final_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[figures] wrote 5 figures to {figures}", flush=True)


def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in frame.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.3f}")
            elif isinstance(value, (int, np.integer)):
                cells.append(f"{value:,}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def stage_report(ctx: dict) -> None:
    out_dir = ctx["out_dir"]
    metrics = json.loads((out_dir / "final_metrics.json").read_text())
    test = metrics["test"]
    clean = metrics["duplicate_free_sensitivity"]
    referral = metrics["referral"]
    calibration = metrics["calibration"]
    errors = metrics["errors"]

    per_class = pd.DataFrame([
        {"Class": label, "Precision": row["precision"], "Recall": row["recall"],
         "F1": row["f1"], "Support": row["support"]}
        for label, row in test["per_class"].items()
    ])
    pairs = pd.DataFrame(errors["confusion_pairs"]).head(6)

    text = f"""# Week 5 — Final Frozen Test Evaluation

Generated {metrics['protocol']['evaluated_at_utc']} from
`reports/week5/final_metrics.json`. The test split was scored once with the
checkpoint frozen at the end of Week 4.

## Protocol

- Model: {metrics['model']['name']}, {metrics['model']['parameters']['total']:,} parameters
- Checkpoint: `{metrics['model']['checkpoint']}`
- SHA-256: `{metrics['model']['checkpoint_sha256']}`
- Inference: {metrics['protocol']['inference']}
- Calibration: validation-fitted T = {metrics['model']['temperature']:.3f}
- Test images: {test['n']} ({metrics['protocol']['clean_test_images']} duplicate-free,
  {metrics['protocol']['leakage_test_images']} in cross-split clusters)
- Bootstrap: {metrics['protocol']['bootstrap_resamples']} resamples

## Headline metrics

| Metric | Value | 95% CI |
| --- | --- | --- |
| Macro F1 | {test['macro_f1']:.3f} | {test['macro_f1_ci95'][0]:.3f}–{test['macro_f1_ci95'][1]:.3f} |
| Accuracy | {test['accuracy']:.3f} | — |
| Balanced accuracy | {test['balanced_accuracy']:.3f} | — |
| Weighted F1 | {test['weighted_f1']:.3f} | — |
| Disease recall (macro) | {test['disease_recall_macro']:.3f} | {test['disease_recall_ci95'][0]:.3f}–{test['disease_recall_ci95'][1]:.3f} |
| Healthy precision | {test['healthy_precision']:.3f} | — |
| ECE (calibrated) | {test['ece']:.3f} | — |
| NLL (calibrated) | {test['nll']:.3f} | — |

![Confusion matrix](figures/confusion_matrix.png)

{markdown_table(per_class)}

![Per-class metrics](figures/per_class_metrics.png)

## Calibration and referral

Temperature scaling moves ECE from {calibration['ece_before']:.3f} to
{calibration['ece_after']:.3f} and NLL from {calibration['nll_before']:.3f} to
{calibration['nll_after']:.3f}; mean confidence falls from
{calibration['mean_confidence_before']:.3f} to
{calibration['mean_confidence_after']:.3f}.

The referral rule (validation-selected threshold {referral['threshold']:.2f})
refers {referral['n_referred']} of {test['n']} images
({referral['referral_rate']:.1%}). On the {referral['coverage']:.1%} retained,
accuracy is {referral['accuracy_retained']:.3f} and disease recall is
{referral['disease_recall_retained']:.3f}. The rule catches
{referral['errors_caught']} of {referral['errors_total']} errors and
{referral['false_negatives_caught']} of {referral['false_negatives_total']}
disease-to-Healthy misses.

![Reliability](figures/reliability.png)

![Referral curve](figures/referral_curve.png)

## Duplicate sensitivity

The full test split scores {test['macro_f1']:.3f} macro F1; the
{clean['n']}-image duplicate-free subset scores {clean['macro_f1']:.3f}
({clean['macro_f1_ci95'][0]:.3f}–{clean['macro_f1_ci95'][1]:.3f}), a difference
of {clean['delta_macro_f1_full_minus_clean']:+.3f}. Removing test-time TTA gives
{metrics['no_tta_sensitivity']['macro_f1']:.3f}, with
{metrics['no_tta_sensitivity']['prediction_agreement_with_tta']:.1%} agreement.

## Errors

{errors['n_errors']} of {test['n']} images are misclassified
({errors['error_rate']:.1%}); {errors['n_disease_errors']} involve a diseased
bird, {errors['n_false_negatives']} are disease-to-Healthy misses, and
{errors['n_healthy_called_disease']} Healthy images are flagged as disease.

{markdown_table(pairs) if len(pairs) else 'No errors.'}

![Grad-CAM](figures/gradcam.png)

## Reproducibility

```bash
python src/week5.py --stage all --data-root <path-to-dataset>
```

The evaluation refused to run twice unless `--force` is passed; the receipt in
`reports/week5/evaluation_receipt.json` records the checkpoint, manifest, and
config hashes used for this run.
"""
    (out_dir / "week5_report.md").write_text(text)
    print(f"[report] wrote {out_dir / 'week5_report.md'}", flush=True)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.data_root is not None:
        cfg["data"]["data_root"] = str(args.data_root)
    root = Path(cfg["data"]["data_root"]).resolve()
    out_dir = Path(cfg["data"]["out_dir"])
    for sub in ("figures", "predictions"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(Path(cfg["data"]["manifest"]))
    device = pick_device(args.device)
    seed_everything(int(cfg["data"].get("seed", 42)))
    model, payload, digest = load_checkpoint(
        Path(cfg["model"]["checkpoint"]), device,
        cfg["model"].get("checkpoint_sha256"))
    print(f"[week5] device {device} | checkpoint {digest[:16]}… "
          f"| {backbone_label(payload['backbone'])}", flush=True)

    ctx = {"cfg": cfg, "root": root, "out_dir": out_dir, "device": device,
           "manifest": manifest, "model": model, "payload": payload,
           "checkpoint_sha256": digest, "config_path": args.config,
           "force": args.force}
    stages = STAGES if args.stage == "all" else (args.stage,)
    started = time.time()
    for stage in stages:
        {"evaluate": stage_evaluate, "figures": stage_figures,
         "report": stage_report}[stage](ctx)
    print(f"[week5] done in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
