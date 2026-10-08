"""Create test_filter folders from confirmed cross-dataset image overlaps.

Run after audit_cross_dataset_overlap.py and human review of candidates.csv.
Original dataset images, labels, and data.yaml files are never modified.

Example:
    python make_disjoint_test_filters.py --urpc URPC2020_1/data.yaml --duo DUO_1/data.yaml --candidates overlap_audit/candidates.csv
"""

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import yaml
from ultralytics.data.utils import check_det_dataset

from audit_cross_dataset_overlap import image_paths


def image_and_label_relative_paths(image):
    for ancestor in image.parents:
        if ancestor.name.lower() == "images":
            relative = image.relative_to(ancestor)
            label = ancestor.parent / "labels" / relative.with_suffix(".txt")
            return relative, label
    raise ValueError("Image is not under an 'images' directory: {}".format(image))


def confirmed_rows(candidate_file, actual_tests, assume_all):
    excluded = {"urpc": defaultdict(list), "duo": defaultdict(list)}
    pending = []
    checked_rows = 0
    with candidate_file.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        needed = {"urpc_split", "duo_split", "urpc_image", "duo_image", "match_type", "confirmed_duplicate"}
        if not needed.issubset(set(reader.fieldnames or [])):
            raise ValueError("candidates.csv is missing required columns: {}".format(sorted(needed)))
        for line_number, row in enumerate(reader, start=2):
            direction = None
            if row["urpc_split"] in {"train", "val"} and row["duo_split"] == "test":
                direction = ("duo", row["duo_image"], row["urpc_image"], row["urpc_split"])
            elif row["duo_split"] in {"train", "val"} and row["urpc_split"] == "test":
                direction = ("urpc", row["urpc_image"], row["duo_image"], row["duo_split"])
            if direction is None:
                continue
            checked_rows += 1
            answer = row["confirmed_duplicate"].strip().lower()
            if row["match_type"] == "exact_bytes":
                confirmed = True
            elif answer in {"yes", "y", "1", "true"}:
                confirmed = True
            elif answer in {"no", "n", "0", "false"}:
                confirmed = False
            elif answer in {"", "pending"}:
                if not assume_all:
                    pending.append(line_number)
                    continue
                confirmed = True
            else:
                raise ValueError("Invalid confirmed_duplicate value at CSV line {}: {}".format(line_number, answer))
            if not confirmed:
                continue
            target_name, target_path, source_path, source_split = direction
            target = Path(target_path).resolve()
            if target not in actual_tests[target_name]:
                raise ValueError("Confirmed target at CSV line {} is not in the current {} test split: {}".format(
                    line_number, target_name, target
                ))
            source = Path(source_path).resolve()
            if not source.is_file():
                raise FileNotFoundError("Confirmed source image is missing: {}".format(source))
            excluded[target_name][target].append({"source_split": source_split, "source_image": str(source)})
    if pending:
        raise ValueError(
            "{} relevant pHash candidate rows have no yes/no decision (first CSV lines: {}). "
            "Review these rows, or use --assume-all-confirmed only if you verified every relevant candidate.".format(
                len(pending), pending[:10]
            )
        )
    return excluded, checked_rows


def plan_dataset(name, yaml_path, test_paths, excluded, folder_name):
    dataset_root = yaml_path.parent
    output_dir = dataset_root / folder_name
    output_yaml = dataset_root / "data_{}.yaml".format(folder_name)
    if output_dir.exists() or output_yaml.exists():
        raise FileExistsError("Output already exists for {}: {} or {}. Choose a new --folder-name.".format(
            name, output_dir, output_yaml
        ))
    kept = [image for image in test_paths if image not in excluded]
    if not kept:
        raise ValueError("No images remain in {} test after filtering".format(name))
    relative_paths = {}
    for image in kept:
        relative, label = image_and_label_relative_paths(image)
        if relative in relative_paths:
            raise ValueError("Two {} test images would overwrite the same output path: {}".format(name, relative))
        relative_paths[relative] = (image, label)
    return {
        "name": name,
        "yaml_path": yaml_path,
        "output_dir": output_dir,
        "output_yaml": output_yaml,
        "test_paths": test_paths,
        "excluded": excluded,
        "relative_paths": relative_paths,
    }


def write_dataset(plan):
    output = plan["output_dir"]
    images_out = output / "images"
    labels_out = output / "labels"
    images_out.mkdir(parents=True)
    labels_out.mkdir(parents=True)
    backgrounds = 0
    for relative, (image, label) in plan["relative_paths"].items():
        destination = images_out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, destination)
        if label.is_file():
            label_destination = labels_out / relative.with_suffix(".txt")
            label_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label, label_destination)
        else:
            backgrounds += 1
    data = yaml.safe_load(plan["yaml_path"].read_text(encoding="utf-8-sig"))
    data["test"] = str(images_out.resolve())
    plan["output_yaml"].write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    source_train = sum(any(match["source_split"] == "train" for match in matches)
                       for matches in plan["excluded"].values())
    source_val = sum(any(match["source_split"] == "val" for match in matches)
                     for matches in plan["excluded"].values())
    report = {
        "target_dataset": plan["name"],
        "original_test_images": len(plan["test_paths"]),
        "excluded_unique_test_images": len(plan["excluded"]),
        "excluded_matching_source_train": source_train,
        "excluded_matching_source_val": source_val,
        "filtered_test_images": len(plan["relative_paths"]),
        "filtered_images_without_label_file": backgrounds,
        "filtered_yaml": str(plan["output_yaml"]),
        "filtered_image_dir": str(images_out),
    }
    (output / "filter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "excluded_images.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["target_image", "matching_source_splits", "matching_source_images"])
        writer.writeheader()
        for target, matches in sorted(plan["excluded"].items()):
            writer.writerow({
                "target_image": str(target),
                "matching_source_splits": ";".join(sorted({m["source_split"] for m in matches})),
                "matching_source_images": ";".join(sorted({m["source_image"] for m in matches})),
            })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urpc", required=True, help="URPC2020_1/data.yaml")
    parser.add_argument("--duo", required=True, help="DUO_1/data.yaml")
    parser.add_argument("--candidates", required=True, help="overlap_audit/candidates.csv")
    parser.add_argument("--folder-name", default="test_filter", help="New folder name under each dataset root")
    parser.add_argument("--assume-all-confirmed", action="store_true",
                        help="Treat blank decisions in relevant pHash rows as confirmed duplicates")
    args = parser.parse_args()
    if Path(args.folder_name).name != args.folder_name or args.folder_name in {"", ".", ".."}:
        parser.error("--folder-name must be a simple folder name")

    yaml_paths = {"urpc": Path(args.urpc).expanduser().resolve(), "duo": Path(args.duo).expanduser().resolve()}
    tests = {}
    for name, yaml_path in yaml_paths.items():
        resolved_data = check_det_dataset(str(yaml_path), autodownload=False)
        tests[name] = image_paths(resolved_data["test"])
        print("{} test: {} images; first: {}".format(name, len(tests[name]), tests[name][0]))
    test_sets = {name: set(paths) for name, paths in tests.items()}
    excluded, reviewed_rows = confirmed_rows(Path(args.candidates).expanduser().resolve(),
                                             test_sets, args.assume_all_confirmed)
    plans = [plan_dataset(name, yaml_paths[name], tests[name], excluded[name], args.folder_name)
             for name in ("urpc", "duo")]
    print("Relevant cross-dataset candidate pairs checked:", reviewed_rows)
    for plan in plans:
        print("{}: {} original test images; {} excluded; {} retained".format(
            plan["name"], len(plan["test_paths"]), len(plan["excluded"]), len(plan["relative_paths"])
        ))
    for plan in plans:
        report = write_dataset(plan)
        print("Created {} with {} test images; YAML: {}".format(
            plan["output_dir"], report["filtered_test_images"], plan["output_yaml"]
        ))


if __name__ == "__main__":
    main()
