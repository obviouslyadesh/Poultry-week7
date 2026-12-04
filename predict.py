"""Single-image and folder inference for the frozen Week 4 checkpoint.

Examples
--------
    python src/predict.py --image ../valid/coryza/065_png_jpg.rf.cbcb4e55662766ba98a84d881426da53.jpg
    python src/predict.py --folder ../valid/coryza --out reports/week5/predictions/folder.csv
    python src/predict.py --image photo.jpg --no-tta --json

The preprocessing here is the same contract used for validation and for the
one-time test evaluation: RGB, squash resize to 224x224, ImageNet mean/std.
Five-view TTA and the validation-fitted temperature are applied by default, so
the CLI reports exactly the distribution that was evaluated in Week 5.

The model abstains (``referral``) when the calibrated top-1 confidence is below
the configured threshold.  That rule was chosen on validation data in Week 4;
it is a triage aid, not a diagnosis.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import LABELS, backbone_label
from week5 import (apply_temperature, eval_transform, load_checkpoint,
                   pick_device, pil_view)

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Bundle:
    model: torch.nn.Module
    device: torch.device
    labels: tuple[str, ...]
    size: int
    views: list[str]
    temperature: float
    threshold: float
    checkpoint: Path
    checkpoint_sha256: str
    backbone: str


def load_bundle(checkpoint: Path | None = None, config: Path | None = None,
                device: str = "auto", verify_hash: bool = True) -> Bundle:
    config_path = config or ROOT / "configs" / "week5.json"
    cfg = json.loads(Path(config_path).read_text())
    checkpoint_path = Path(checkpoint) if checkpoint else ROOT / cfg["model"]["checkpoint"]
    target = pick_device(device)
    expected = cfg["model"].get("checkpoint_sha256") if verify_hash else None
    model, payload, digest = load_checkpoint(checkpoint_path, target, expected)
    return Bundle(
        model=model, device=target, labels=tuple(LABELS),
        size=int(cfg["model"]["img_size"]),
        views=list(cfg["test"]["tta_views"]),
        temperature=float(cfg["model"]["temperature"]),
        threshold=float(cfg["test"]["referral_threshold"]),
        checkpoint=checkpoint_path, checkpoint_sha256=digest,
        backbone=backbone_label(payload["backbone"]),
    )


@torch.inference_mode()
def _probabilities(bundle: Bundle, image: Image.Image, tta: bool) -> np.ndarray:
    transform = eval_transform(bundle.size)
    views = bundle.views if tta else ["identity"]
    outputs = []
    for name in views:
        tensor = transform(pil_view(name)(image)).unsqueeze(0).to(bundle.device)
        logits = bundle.model(tensor)[0].cpu().numpy()
        shifted = logits - logits.max()
        outputs.append(np.exp(shifted) / np.exp(shifted).sum())
    return np.mean(outputs, axis=0)


def predict_image(bundle: Bundle, path: Path, tta: bool = True,
                  top_k: int = 3) -> dict:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        probabilities = _probabilities(bundle, rgb, tta)
    calibrated = apply_temperature(probabilities[None, :], bundle.temperature)[0]
    order = np.argsort(calibrated)[::-1][:top_k]
    top1 = int(order[0])
    return {
        "image": str(path),
        "prediction": bundle.labels[top1],
        "confidence": float(probabilities[top1]),
        "calibrated_confidence": float(calibrated[top1]),
        "referral": bool(calibrated[top1] < bundle.threshold),
        "threshold": bundle.threshold,
        "tta": tta,
        "top_k": [
            {"label": bundle.labels[int(i)], "probability": float(probabilities[i]),
             "calibrated_probability": float(calibrated[i])}
            for i in order
        ],
        "scores": {label: float(probabilities[i])
                   for i, label in enumerate(bundle.labels)},
    }


def predict_folder(bundle: Bundle, folder: Path, tta: bool = True,
                   recursive: bool = False) -> list[dict]:
    pattern = "**/*" if recursive else "*"
    paths = sorted(path for path in folder.glob(pattern)
                   if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    return [predict_image(bundle, path, tta=tta) for path in paths]


def format_result(result: dict) -> str:
    lines = [
        f"{Path(result['image']).name}",
        f"  {'class':<12} {'P':>6}  {'P (cal)':>8}",
    ]
    for entry in result["top_k"]:
        lines.append(f"  {entry['label']:<12} {entry['probability']:6.3f}  "
                     f"{entry['calibrated_probability']:8.3f}")
    if result["referral"]:
        lines.append(f"  -> below confidence {result['threshold']:.2f}: "
                     "refer to a veterinarian (low confidence)")
    else:
        lines.append(f"  -> {result['prediction']} "
                     f"(calibrated {result['calibrated_confidence']:.3f})")
    return "\n".join(lines)


def write_csv(results: list[dict], path: Path) -> None:
    import pandas as pd

    rows = []
    for result in results:
        row = {
            "image": result["image"],
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "calibrated_confidence": result["calibrated_confidence"],
            "referral": result["referral"],
        }
        for label in LABELS:
            row[f"p_{label}"] = result["scores"][label]
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="One image file")
    source.add_argument("--folder", type=Path, help="A folder of images")
    parser.add_argument("--out", type=Path, default=None,
                        help="CSV path for folder predictions")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args()

    tta = not args.no_tta
    bundle = load_bundle(args.checkpoint, args.config, args.device)

    if args.image:
        if not args.image.exists():
            raise SystemExit(f"Image not found: {args.image}")
        result = predict_image(bundle, args.image, tta=tta, top_k=args.top_k)
        print(json.dumps(result, indent=2) if args.json else format_result(result))
        return

    if not args.folder.is_dir():
        raise SystemExit(f"Folder not found: {args.folder}")
    results = predict_folder(bundle, args.folder, tta=tta, recursive=args.recursive)
    if not results:
        raise SystemExit(f"No images found in {args.folder}")
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            print(format_result(result))
            print()
        referred = sum(result["referral"] for result in results)
        print(f"{len(results)} images | {referred} referred | "
              f"checkpoint {bundle.checkpoint_sha256[:16]}…")
    if args.out:
        write_csv(results, args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
