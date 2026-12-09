"""Recompute multi-seed statistics from the run-level CSV."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import ttest_rel

METRICS = ("map50_percent", "map50_95_percent")
EXPECTED_SEEDS = {0, 13, 37, 71, 113}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", nargs="?", type=Path,
                        default=Path(__file__).with_name("seed_metrics.csv"))
    args = parser.parse_args()

    groups = defaultdict(dict)
    with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["model"])
            seed = int(row["seed"])
            values = {metric: float(row[metric]) for metric in METRICS}
            if seed in groups[key]:
                parser.error(f"Duplicate result for {key}, seed {seed}")
            if not all(math.isfinite(value) and 0 <= value <= 100 for value in values.values()):
                parser.error(f"Invalid percentage for {key}, seed {seed}")
            groups[key][seed] = values

    expected = {(dataset, model) for dataset in ("DUO", "URPC2020")
                for model in ("YOLO11", "LUOD-YOLO11")}
    if groups.keys() != expected or any(runs.keys() != EXPECTED_SEEDS for runs in groups.values()):
        parser.error("Expected both models on both datasets with all five matched seeds")

    for dataset in ("DUO", "URPC2020"):
        for metric in METRICS:
            print(f"{dataset} / {metric}")
            baseline = [groups[dataset, "YOLO11"][seed][metric] for seed in sorted(EXPECTED_SEEDS)]
            proposed = [groups[dataset, "LUOD-YOLO11"][seed][metric] for seed in sorted(EXPECTED_SEEDS)]
            for model, values in (("YOLO11", baseline), ("LUOD-YOLO11", proposed)):
                print(f"  {model}: mean={mean(values):.6f}%, sample SD={stdev(values):.6f} pp")
            result = ttest_rel(proposed, baseline)
            difference = mean(p - b for p, b in zip(proposed, baseline))
            print(f"  Paired mean difference={difference:.6f} pp, t(4)={result.statistic:.6f}, "
                  f"two-sided p={result.pvalue:.8g}")


if __name__ == "__main__":
    main()
