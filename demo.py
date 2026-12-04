"""Interactive command-line demo of the frozen five-class classifier.

    python src/demo.py                       # prompt for image paths
    python src/demo.py --image photo.jpg     # one shot
    python src/demo.py --folder ../valid/coryza   # quick contact-sheet review

The demo prints the top-3 classes as bars plus the referral decision, using the
same TTA + temperature path as ``src/predict.py`` and the frozen test evaluation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from predict import IMAGE_SUFFIXES, load_bundle, predict_image

BAR_WIDTH = 28


def show(result: dict) -> None:
    print(f"\n{Path(result['image']).name}")
    print("-" * 52)
    for entry in result["top_k"]:
        filled = int(round(entry["probability"] * BAR_WIDTH))
        bar = "#" * filled + "." * (BAR_WIDTH - filled)
        print(f"  {entry['label']:<11} {bar} {entry['probability']:.3f}")
    if result["referral"]:
        print(f"  Refer to a veterinarian: confidence "
              f"{result['calibrated_confidence']:.3f} < {result['threshold']:.2f}")
    else:
        print(f"  Most likely: {result['prediction']} "
              f"(calibrated confidence {result['calibrated_confidence']:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--folder", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()

    bundle = load_bundle(args.checkpoint, device=args.device)
    tta = not args.no_tta
    print(f"Loaded {bundle.backbone} | sha256 {bundle.checkpoint_sha256[:16]}… | "
          f"TTA {'on' if tta else 'off'}")

    if args.image:
        show(predict_image(bundle, args.image, tta=tta))
        return

    if args.folder:
        if not args.folder.is_dir():
            raise SystemExit(f"Folder not found: {args.folder}")
        for path in sorted(args.folder.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                show(predict_image(bundle, path, tta=tta))
        return

    print("Enter image paths one per line; blank line or Ctrl-D to quit.")
    while True:
        try:
            raw = input("image> ").strip().strip('"').strip("'")
        except EOFError:
            print()
            break
        if not raw:
            break
        path = Path(raw).expanduser()
        if not path.exists():
            print(f"  not found: {path}")
            continue
        show(predict_image(bundle, path, tta=tta))


if __name__ == "__main__":
    main()
