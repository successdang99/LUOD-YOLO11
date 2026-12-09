# Multi-seed evaluation

[seed_metrics.csv](seed_metrics.csv) contains 20 run-level results: two datasets (DUO and URPC2020), two models, and five seeds (0, 13, 37, 71, 113) per dataset and model. AP values are in percent. The CSV preserves the source export's model label, `LUOD-YOLO11`. The dataset splits used in the cross-dataset overlap audit are documented [here](../cross_dataset_overlap/README.md).

## Recompute the statistics

For each dataset, model, and metric, compute the arithmetic mean and sample standard deviation (denominator n - 1) using the five seed-level results. To compare models, pair results by dataset and seed, then apply a two-sided paired t-test to the five proposed-minus-baseline differences for each metric. Mean differences are in percentage points. The p-values are unadjusted. With five pairs, the paired t-test relies on the differences being approximately normally distributed and independent across seeds.

In a spreadsheet, use `AVERAGE` and `STDEV.S` for the five runs per model. Align the proposed and baseline values by seed in two columns, then use `T.TEST(proposed_range, baseline_range, 2, 1)` to obtain the two-sided paired p-value. Repeat for each dataset and AP metric.