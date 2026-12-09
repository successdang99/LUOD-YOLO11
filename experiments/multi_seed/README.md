# Multi-seed evaluation

[seed_metrics.csv](seed_metrics.csv) contains 20 run-level results: two datasets (DUO and URPC2020), two models, and five seeds (0, 13, 37, 71, 113) per dataset and model. AP values are in percent. The CSV preserves the source export's model label, `LUOD-YOLO11`. The dataset splits used in the cross-dataset overlap audit are documented [here](../cross_dataset_overlap/README.md).

## Recompute the statistics

From the repository root:

```sh
python -m pip install scipy
python experiments/multi_seed/recompute_statistics.py
```

For each dataset, model, and metric, the script computes the arithmetic mean and sample standard deviation (denominator n - 1). To compare models, it pairs results by dataset and seed, then applies a two-sided paired t-test to the five proposed-minus-baseline differences for each metric. Mean differences are in percentage points. The script reports unadjusted p-values. With five pairs, the paired t-test relies on the differences being approximately normally distributed and independent across seeds.
