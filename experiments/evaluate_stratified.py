"""Evaluate an existing YOLO checkpoint by object scale without retraining.

The script reads a YOLO-format detection dataset and evaluates a checkpoint on
one existing split (normally ``test``).  It converts annotations and
predictions to a canonical 640 x 640 coordinate system in memory, then uses
COCOeval's standard small/medium/large area ranges:

    small:  area < 32^2
    medium: 32^2 <= area < 96^2
    large:  area >= 96^2

No images, labels, model YAML files, or training code are modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Allow direct execution from the experiments folder without installing this
# repository's local ``ultralytics`` package into the active environment.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError as exc:  # pragma: no cover - depends on the user's runtime
    raise SystemExit(
        "Missing dependency: pycocotools. Install it in the training environment with "
        "`pip install pycocotools`."
    ) from exc

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset, img2label_paths


SCALE_NAMES = ("small", "medium", "large")
SMALL_AREA = 32**2
MEDIUM_AREA = 96**2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an existing YOLO detector by object scale without retraining."
    )
    parser.add_argument("--weights", type=Path, required=True, help="Path to an existing best.pt checkpoint.")
    parser.add_argument("--data", type=Path, required=True, help="Path to the existing dataset data.yaml.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test", help="Dataset split to evaluate.")
    parser.add_argument("--imgsz", type=int, default=640, help="Canonical evaluation resolution used for scale bins.")
    parser.add_argument("--device", default="0", help="Ultralytics device argument, e.g. 0, cpu, or 0,1.")
    parser.add_argument("--conf", type=float, default=0.001, help="Low threshold required for AP computation.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold used for predictions.")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per image.")
    parser.add_argument(
        "--labels-root",
        type=Path,
        default=None,
        help="Optional folder containing YOLO .txt labels when they are not under a standard labels/ directory.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Metrics JSON written by this script.")
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Also save COCO-format detections beside the metrics JSON for reproducibility.",
    )
    return parser.parse_args()


def normalize_names(names: Any) -> List[str]:
    """Return class names in their zero-based YOLO order."""
    if isinstance(names, dict):
        return [str(name) for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
    return [str(name) for name in names]


def load_yolo_labels(label_path: Path) -> np.ndarray:
    """Load a YOLO detection label file as an N x 5 float array."""
    if not label_path.is_file() or label_path.stat().st_size == 0:
        return np.empty((0, 5), dtype=np.float64)

    labels = np.loadtxt(label_path, dtype=np.float64, ndmin=2)
    if labels.shape[1] < 5:
        raise ValueError(f"Expected at least five columns in {label_path}, found {labels.shape[1]}.")
    return labels[:, :5]


def xywhn_to_coco(xywhn: np.ndarray, imgsz: int) -> List[float]:
    """Convert a normalized YOLO xywh box to COCO xywh in canonical pixels."""
    x_center, y_center, width, height = (float(value) for value in xywhn)
    width *= imgsz
    height *= imgsz
    x_min = (x_center * imgsz) - (width / 2)
    y_min = (y_center * imgsz) - (height / 2)
    return [x_min, y_min, width, height]


def scale_name(area: float) -> str:
    if area < SMALL_AREA:
        return "small"
    if area < MEDIUM_AREA:
        return "medium"
    return "large"


def label_path_for_image(image_path: Path, labels_root: Optional[Path]) -> Path:
    """Locate a YOLO label using the standard mapping or an explicitly supplied label folder."""
    standard_path = Path(img2label_paths([str(image_path)])[0])
    if labels_root is None:
        return standard_path

    image_parts = image_path.parts
    try:
        images_index = next(index for index, part in enumerate(image_parts) if part.lower() == "images")
        relative_path = Path(*image_parts[images_index + 1 :]).with_suffix(".txt")
    except StopIteration:
        relative_path = image_path.with_suffix(".txt").name

    explicit_path = labels_root / relative_path
    if explicit_path.is_file() or not standard_path.is_file():
        return explicit_path
    return standard_path


def finite_or_none(value: float) -> Optional[float]:
    """COCOeval uses -1 when a metric is undefined because a bin has no samples."""
    value = float(value)
    return None if not np.isfinite(value) or value < 0 else value


def build_coco_dataset(
    model: YOLO,
    source: Union[str, Path, List[str]],
    class_names: List[str],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Counter, Dict[str, Any]]:
    """Run one prediction pass and produce in-memory COCO ground truth and detections."""
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    detections: List[Dict[str, Any]] = []
    annotation_id = 1
    scale_counts: Counter[str] = Counter()
    label_files_found = 0
    missing_label_examples: List[str] = []

    results = model.predict(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        device=args.device,
        stream=True,
        save=False,
        verbose=False,
        batch=16,
    )

    for image_id, result in enumerate(results, start=1):
        image_path = Path(result.path)
        label_path = label_path_for_image(image_path, args.labels_root)
        if label_path.is_file():
            label_files_found += 1
        elif len(missing_label_examples) < 3:
            missing_label_examples.append(f"image: {image_path} | expected label: {label_path}")
        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": args.imgsz,
                "height": args.imgsz,
            }
        )

        for label in load_yolo_labels(label_path):
            class_id = int(label[0])
            if class_id < 0 or class_id >= len(class_names):
                raise ValueError(f"Class id {class_id} in {label_path} is outside the dataset class range.")

            bbox = xywhn_to_coco(label[1:5], args.imgsz)
            area = bbox[2] * bbox[3]
            scale_counts[scale_name(area)] += 1
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": class_id + 1,
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

        if result.boxes is None or len(result.boxes) == 0:
            continue

        xywhn = result.boxes.xywhn.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for box, score, class_id in zip(xywhn, scores, classes):
            if class_id < 0 or class_id >= len(class_names):
                raise ValueError(f"Predicted class id {class_id} is outside the dataset class range.")
            detections.append(
                {
                    "image_id": image_id,
                    "category_id": int(class_id) + 1,
                    "bbox": xywhn_to_coco(box, args.imgsz),
                    "score": float(score),
                }
            )

    dataset = {
        "info": {"description": "In-memory YOLO scale-stratified evaluation"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": index + 1, "name": name} for index, name in enumerate(class_names)],
    }
    diagnostics = {
        "label_files_found": label_files_found,
        "missing_label_examples": missing_label_examples,
    }
    return dataset, detections, scale_counts, diagnostics


def evaluate(coco_dataset: Dict[str, Any], detections: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Compute standard COCO AP and AR values, including the three scale bins."""
    if not coco_dataset["annotations"]:
        raise ValueError("No ground-truth annotations were found in the selected split.")

    coco_gt = COCO()
    coco_gt.dataset = coco_dataset
    coco_gt.createIndex()
    if detections:
        coco_dt = coco_gt.loadRes(detections)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {"images": coco_dataset["images"], "categories": coco_dataset["categories"], "annotations": []}
        coco_dt.createIndex()

    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = [image["id"] for image in coco_dataset["images"]]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    return {
        "AP": finite_or_none(evaluator.stats[0]),
        "AP50": finite_or_none(evaluator.stats[1]),
        "AP75": finite_or_none(evaluator.stats[2]),
        "AP_small": finite_or_none(evaluator.stats[3]),
        "AP_medium": finite_or_none(evaluator.stats[4]),
        "AP_large": finite_or_none(evaluator.stats[5]),
        "AR_small": finite_or_none(evaluator.stats[9]),
        "AR_medium": finite_or_none(evaluator.stats[10]),
        "AR_large": finite_or_none(evaluator.stats[11]),
    }


def main() -> None:
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.weights}")
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    if args.imgsz <= 0:
        raise ValueError("--imgsz must be a positive integer.")

    data = check_det_dataset(str(args.data))
    source = data.get(args.split)
    if not source:
        raise ValueError(f"The dataset YAML does not define a '{args.split}' split.")

    class_names = normalize_names(data["names"])
    model = YOLO(str(args.weights))
    coco_dataset, detections, scale_counts, diagnostics = build_coco_dataset(model, source, class_names, args)
    if not coco_dataset["annotations"]:
        details = "\n".join(diagnostics["missing_label_examples"])
        raise ValueError(
            f"No ground-truth annotations were found in split '{args.split}'. "
            f"Label files found: {diagnostics['label_files_found']} of {len(coco_dataset['images'])}.\n{details}\n"
            "Use --split val if test has no labels, or pass --labels-root with the folder containing the .txt labels."
        )
    metrics = evaluate(coco_dataset, detections)

    output = {
        "weights": str(args.weights.resolve()),
        "data": str(args.data.resolve()),
        "split": args.split,
        "canonical_imgsz": args.imgsz,
        "scale_definition": {
            "small": f"area < {SMALL_AREA}",
            "medium": f"{SMALL_AREA} <= area < {MEDIUM_AREA}",
            "large": f"area >= {MEDIUM_AREA}",
        },
        "image_count": len(coco_dataset["images"]),
        "label_files_found": diagnostics["label_files_found"],
        "instance_counts": {name: int(scale_counts[name]) for name in SCALE_NAMES},
        "detection_count": len(detections),
        "metrics": metrics,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    if args.save_predictions:
        predictions_path = args.output.with_name(f"{args.output.stem}_predictions.json")
        predictions_path.write_text(json.dumps(detections, indent=2), encoding="utf-8")

    print(json.dumps(output, indent=2))
    print(f"\nSaved metrics to: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
