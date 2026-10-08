# LUOD-YOLO11

Research code and checkpoints for **LUOD-YOLO11: A Lightweight Underwater Object Detection Network Based on YOLO11**. The detector combines C3k2-DCNv3, C2CAA, a P2-LSDECD head, and WIoU v3. This codebase is based on Ultralytics 8.3.24 and contains a CUDA implementation of DCNv3.

## Repository contents

- `ultralytics/`: the modified model implementation, loss, architecture YAML files, and DCNv3 source.
- `models/DUO_1/LUOD-YOLO11/weights/best.pt` and `models/URPC2020_1/LUOD-YOLO11/weights/best.pt`: the reported seed-0 checkpoints.
- `experiments/evaluate_stratified.py`: COCO AP by object size.
- `get_FPS.py`: batch-1 forward-pass latency, FPS, and peak allocated GPU memory.
- `audit_cross_dataset_overlap.py` and `make_disjoint_test_filters.py`: cross-dataset overlap screening and filtered-test construction.

The DUO and URPC2020 images are not included. Obtain the reorganized `DUO_1` and `URPC2020_1` datasets described in the paper, preserving their class order and train/validation/test splits. Supply a YOLO-format `data.yaml` with paths valid on your machine.

## Setup

Use a Python environment with a CUDA-enabled PyTorch installation compatible with your GPU and CUDA toolkit. Then install the base dependencies and build the bundled DCNv3 extension in the same environment:

```bash
python -m pip install "ultralytics==8.3.24" einops timm pycocotools ImageHash
python -m pip install ./ultralytics/nn/modules/ops_dcnv3
```

Run the commands below from the repository root so Python imports the modified local `ultralytics` package. Verify the import path before evaluation:

```bash
python -c "import ultralytics; print(ultralytics.__version__, ultralytics.__file__)"
```

The printed file path should point inside this repository. The DCNv3 build requires a working CUDA compiler; CPU-only PyTorch is not sufficient for the bundled extension.

## Evaluate a checkpoint

For DUO, run the following from the repository root, replacing the dataset YAML path with your local path:

```python
from ultralytics import YOLO

model = YOLO("models/DUO_1/LUOD-YOLO11/weights/best.pt")
metrics = model.val(
    data="/path/to/DUO_1/data.yaml",
    split="test",
    imgsz=640,
    batch=16,
    device=0,
)
print(metrics.box.map50, metrics.box.map)
```

For URPC2020, use `models/URPC2020_1/LUOD-YOLO11/weights/best.pt` and the corresponding dataset YAML. `split="test"` refers to the YAML key, not the test directory's name. Report the seed-0 checkpoint result separately from any five-seed mean.

## Scale-specific AP

```bash
python experiments/evaluate_stratified.py \
  --weights models/DUO_1/LUOD-YOLO11/weights/best.pt \
  --data /path/to/DUO_1/data.yaml \
  --split test --imgsz 640 --device 0 \
  --output duo_scale_ap.json
```

The script maps original-image-normalized ground-truth and predicted boxes independently along both axes onto a canonical 640 x 640 coordinate plane. It uses COCO area thresholds of less than 32^2, 32^2 to less than 96^2, and at least 96^2 square pixels for small, medium, and large objects. This canonical mapping is for area stratification; model inference uses aspect-ratio-preserving letterbox preprocessing.

## Inference benchmark

```bash
python get_FPS.py \
  --weights models/DUO_1/LUOD-YOLO11/weights/best.pt \
  --device 0 --batch 1 --imgs 640 640
```

The benchmark uses a synthetic input, 200 warm-up passes, and 1,000 timed forward passes by default. GPU timing is synchronized, and peak allocated memory is reset after warm-up. These numbers describe model forward-pass inference on the specified hardware, not end-to-end camera or deployment latency.

## Cross-dataset overlap

`audit_cross_dataset_overlap.py` screens the actual split lists using byte hashes and perceptual hashes. `make_disjoint_test_filters.py` copies retained target-test images and labels without altering the originals. For example:

```bash
python audit_cross_dataset_overlap.py --urpc /path/to/URPC2020_1/data.yaml --duo /path/to/DUO_1/data.yaml --output overlap_audit
python make_disjoint_test_filters.py --urpc /path/to/URPC2020_1/data.yaml --duo /path/to/DUO_1/data.yaml --candidates overlap_audit/candidates.csv --assume-all-confirmed
```

The `--assume-all-confirmed` option conservatively excludes all unreviewed pHash candidates in source train/validation versus target test; it does **not** mean that every pair was manually confirmed. Inspect the screening report and document the threshold, overlap counts, and retained-test counts for the particular dataset copies used. Evaluate both YOLO11 and LUOD-YOLO11 against the same filtered target-test list when comparing transfer results.

## Reproducibility notes

The `args.yaml` files stored with the checkpoints record run arguments, including machine-specific paths that must be replaced locally. Before treating this repository as a complete training release, verify those arguments against the submitted manuscript and provide a portable dependency specification and the exact training command. Do not infer the optimizer or learning-rate schedule from a checkpoint filename.

This repository includes a modified version of [Ultralytics 8.3.24](https://github.com/ultralytics/ultralytics/tree/v8.3.24), distributed under AGPL-3.0 (see `LICENSE`). The DCNv3 CUDA extension is derived from [InternImage](https://github.com/OpenGVLab/InternImage), distributed under the MIT License (see `ultralytics/nn/modules/ops_dcnv3/LICENSE`). Original source notices are retained.
