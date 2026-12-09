# Cross-dataset image overlap

The experiments use the reorganized datasets provided by Zhao et al. in their FEB-YOLOv8 study.

- [DUO_1 on Figshare](https://doi.org/10.6084/m9.figshare.26661460)
- [URPC2020_1 on Figshare](https://doi.org/10.6084/m9.figshare.26660224)

Zhao et al., “FEB-YOLOv8: A multi-scale lightweight detection model for underwater object detection,” PLOS ONE, 2024. [Article DOI](https://doi.org/10.1371/journal.pone.0311173)

The study's train, validation, and test paths are `train/images`, `valid/images`, and `test/images`, respectively. The manifests identify the exact test images by paths relative to the common parent of the two dataset roots, using Windows-style backslashes. On POSIX systems, replace backslashes with forward slashes when resolving the paths.

| Target test dataset | Train / validation / test | Candidate pairs against source train + validation | Unique test images excluded | Test images retained |
|---|---:|---:|---:|---:|
| DUO | 3,645 / 520 / 1,043 | 525 | 523 | 520 |
| URPC2020 | 3,880 / 554 / 1,109 | 521 | 510 | 599 |

## Audit and filtering

[audit_cross_dataset_overlap.py](../../audit_cross_dataset_overlap.py) checks exact matches by comparing SHA-256 digests of original file bytes. It applies EXIF orientation, converts images to RGB, computes a 64-bit ImageHash pHash (`hash_size=8`), and flags near-match candidates at Hamming distance ≤ 6. [summary.csv](summary.csv) reports all nine split combinations. The filter uses only the four combinations pairing the target test set with the other dataset's train and validation splits, in both directions.

Each candidate pair links one target image and one source image. A target test image can match multiple source images and contributes one entry to the excluded manifest. All 1,046 candidate pairs used for filtering (525 for the DUO test set and 521 for the URPC2020 test set) were visually inspected. The published manifests reflect the exclusion of all target test images flagged in those comparisons. The archived candidate CSV retains the original blank decision fields. pHash screening can flag visually distinct images and can miss near-duplicates, so the retained split may still contain undetected overlaps.

With the study's dataset YAMLs available and the repository's Ultralytics environment active, install Pillow and ImageHash if needed. From the repository root, run:

```sh
python -m pip install Pillow ImageHash
python audit_cross_dataset_overlap.py --urpc "/path/to/URPC2020_1/data.yaml" --duo "/path/to/DUO_1/data.yaml" --threshold 6 --output overlap_audit
python make_disjoint_test_filters.py --urpc "/path/to/URPC2020_1/data.yaml" --duo "/path/to/DUO_1/data.yaml" --candidates overlap_audit/candidates.csv --folder-name test_filter_reproduced --assume-all-confirmed
```

Use `--assume-all-confirmed` to reproduce the published split from a fresh audit, which initializes the per-pair decision fields as blank. Alternatively, use the retained manifests directly to select the same images and their corresponding labels from the original test splits.
