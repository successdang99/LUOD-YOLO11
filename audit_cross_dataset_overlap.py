"""Audit image overlap between the actual Ultralytics dataset splits.

Examples:
    python audit_cross_dataset_overlap.py --urpc ../URPC2020_1/data.yaml --duo ../DUO_1/data.yaml
    python audit_cross_dataset_overlap.py --urpc ../URPC2020_1/data.yaml --duo ../DUO_1/data.yaml --threshold 8

The pHash threshold only selects candidates for human review. It does not
automatically classify near-duplicate images as confirmed duplicates.
"""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import imagehash
from PIL import Image, ImageOps
from ultralytics.data.utils import check_det_dataset


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def image_paths(source):
    """Return paths from a split directory, image, or Ultralytics image list."""
    sources = source if isinstance(source, (list, tuple)) else [source]
    result = set()
    for item in sources:
        path = Path(item).expanduser().resolve()
        if path.is_dir():
            result.update(p.resolve() for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name = line.strip()
                if not name:
                    continue
                image = Path(name)
                if not image.is_absolute():
                    image = path.parent / image
                result.add(image.resolve())
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            result.add(path)
        else:
            raise FileNotFoundError("Unsupported or missing split source: {}".format(path))
    missing = [p for p in result if not p.is_file()]
    if missing:
        raise FileNotFoundError("Image list references missing file: {}".format(missing[0]))
    return sorted(result)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(path):
    with Image.open(path) as image:
        oriented = ImageOps.exif_transpose(image)
        perceptual_hash = int(str(imagehash.phash(oriented.convert("RGB"), hash_size=8)), 16)
    return {"path": path, "sha256": file_sha256(path), "phash": perceptual_hash}


def hamming_distance(left, right):
    bits = left ^ right
    return bits.bit_count() if hasattr(bits, "bit_count") else bin(bits).count("1")


def compare(left, right, left_split, right_split, threshold):
    candidates = []
    exact_urpc = set()
    exact_duo = set()
    near_urpc = set()
    near_duo = set()
    for a in left:
        for b in right:
            exact = a["sha256"] == b["sha256"]
            distance = hamming_distance(a["phash"], b["phash"])
            if not exact and distance > threshold:
                continue
            kind = "exact_bytes" if exact else "phash_candidate"
            candidates.append({
                "urpc_split": left_split,
                "duo_split": right_split,
                "urpc_image": str(a["path"]),
                "duo_image": str(b["path"]),
                "match_type": kind,
                "phash_distance": distance,
                "confirmed_duplicate": "yes" if exact else "",
            })
            (exact_urpc if exact else near_urpc).add(str(a["path"]))
            (exact_duo if exact else near_duo).add(str(b["path"]))
    summary = {
        "urpc_split": left_split,
        "duo_split": right_split,
        "urpc_images": len(left),
        "duo_images": len(right),
        "exact_pairs": sum(row["match_type"] == "exact_bytes" for row in candidates),
        "near_candidate_pairs": sum(row["match_type"] == "phash_candidate" for row in candidates),
        "urpc_images_with_exact_match": len(exact_urpc),
        "duo_images_with_exact_match": len(exact_duo),
        "urpc_images_with_near_candidate": len(near_urpc),
        "duo_images_with_near_candidate": len(near_duo),
        "urpc_images_flagged_total": len(exact_urpc | near_urpc),
        "duo_images_flagged_total": len(exact_duo | near_duo),
    }
    return candidates, summary


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_review_html(path, candidates):
    lines = [
        "<!doctype html><html lang='en'><meta charset='utf-8'>",
        "<title>Cross-dataset image overlap review</title>",
        "<style>body{font:14px Arial,sans-serif;margin:24px}article{border-top:1px solid #aaa;padding:16px 0}section{display:flex;gap:20px}figure{margin:0;width:46%}img{max-width:100%;max-height:320px}figcaption{overflow-wrap:anywhere}</style>",
        "<h1>Cross-dataset image overlap candidates</h1>",
        "<p>Inspect each pair before marking confirmed_duplicate in candidates.csv. pHash matches are screening results, not proof of duplication.</p>",
    ]
    for index, row in enumerate(candidates, 1):
        left = Path(row["urpc_image"])
        right = Path(row["duo_image"])
        label = "{} / {} | {} | pHash distance {}".format(
            row["urpc_split"], row["duo_split"], row["match_type"], row["phash_distance"]
        )
        lines.append("<article><h2>{}. {}</h2><section>".format(index, html.escape(label)))
        for dataset, image in (("URPC2020", left), ("DUO", right)):
            lines.append(
                "<figure><img loading='lazy' src='{}'><figcaption>{}: {}</figcaption></figure>".format(
                    html.escape(image.as_uri(), quote=True), dataset, html.escape(str(image))
                )
            )
        lines.append("</section></article>")
    lines.append("</html>")
    path.write_text("\n".join(lines), encoding="utf-8")


def finalize_report(output):
    candidate_file = output / "candidates.csv"
    with candidate_file.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summaries = []
    for urpc_split in SPLITS:
        for duo_split in SPLITS:
            relevant = [r for r in rows if r["urpc_split"] == urpc_split and r["duo_split"] == duo_split]
            confirmed = []
            pending = 0
            for row in relevant:
                answer = row["confirmed_duplicate"].strip().lower()
                if row["match_type"] == "exact_bytes" or answer in {"yes", "y", "1", "true"}:
                    confirmed.append(row)
                elif answer in {"", "pending"}:
                    pending += 1
                elif answer not in {"no", "n", "0", "false"}:
                    raise ValueError("Invalid confirmed_duplicate value: {}".format(answer))
            summaries.append({
                "urpc_split": urpc_split,
                "duo_split": duo_split,
                "confirmed_pairs": len(confirmed),
                "confirmed_urpc_images": len({r["urpc_image"] for r in confirmed}),
                "confirmed_duo_images": len({r["duo_image"] for r in confirmed}),
                "pending_near_candidates": pending,
            })
    write_csv(output / "confirmed_summary.csv", summaries, list(summaries[0]))
    for urpc_split, duo_split in (("train", "test"), ("test", "train")):
        row = next(r for r in summaries if r["urpc_split"] == urpc_split and r["duo_split"] == duo_split)
        target = "duo" if duo_split == "test" else "urpc"
        print("URPC {} vs DUO {}: {} confirmed pairs, {} affected {} test images, {} pending candidates".format(
            urpc_split, duo_split, row["confirmed_pairs"],
            row["confirmed_{}_images".format(target)], target.upper(), row["pending_near_candidates"]
        ))
    print("Confirmed counts saved to:", output / "confirmed_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urpc", help="Path to URPC2020_1/data.yaml")
    parser.add_argument("--duo", help="Path to DUO_1/data.yaml")
    parser.add_argument("--output", default="overlap_audit", help="Directory for reports")
    parser.add_argument("--threshold", type=int, default=6, help="Maximum 64-bit pHash Hamming distance for review candidates")
    parser.add_argument("--finalize", action="store_true", help="Summarize yes/no decisions recorded in candidates.csv")
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    if args.finalize:
        finalize_report(output)
        return
    if not args.urpc or not args.duo:
        parser.error("--urpc and --duo are required unless --finalize is used")
    if not 0 <= args.threshold <= 64:
        parser.error("--threshold must be between 0 and 64")

    datasets = {
        "urpc": check_det_dataset(str(Path(args.urpc).resolve()), autodownload=False),
        "duo": check_det_dataset(str(Path(args.duo).resolve()), autodownload=False),
    }
    split_paths = {}
    for dataset_name, data in datasets.items():
        for split in SPLITS:
            if not data.get(split):
                raise ValueError("{} data.yaml has no '{}' split".format(dataset_name, split))
            paths = image_paths(data[split])
            if not paths:
                raise ValueError("{} {} split has no images".format(dataset_name, split))
            split_paths[(dataset_name, split)] = paths
            print("{} {}: {} images; first: {}".format(dataset_name, split, len(paths), paths[0]))

    cache = {}
    failed = []
    split_info = {}
    for key, paths in split_paths.items():
        images = []
        for index, path in enumerate(paths, 1):
            if path not in cache:
                try:
                    cache[path] = fingerprint(path)
                except Exception as exc:
                    failed.append({"image": str(path), "error": str(exc)})
                    cache[path] = None
            if cache[path] is not None:
                images.append(cache[path])
            if index % 500 == 0 or index == len(paths):
                print("Fingerprinting {} {}: {}/{}".format(key[0], key[1], index, len(paths)), flush=True)
        split_info[key] = images

    output.mkdir(parents=True, exist_ok=True)
    if (output / "candidates.csv").exists():
        parser.error("{} already exists; choose a new --output directory to preserve review decisions".format(output / "candidates.csv"))
    candidates = []
    summaries = []
    for urpc_split in SPLITS:
        for duo_split in SPLITS:
            matches, summary = compare(
                split_info[("urpc", urpc_split)], split_info[("duo", duo_split)],
                urpc_split, duo_split, args.threshold,
            )
            candidates.extend(matches)
            summaries.append(summary)
            print("Compared URPC {} with DUO {}: {} candidate pairs".format(
                urpc_split, duo_split, len(matches)
            ), flush=True)

    candidates.sort(key=lambda row: (
        row["match_type"] != "exact_bytes", row["phash_distance"],
        row["urpc_split"], row["duo_split"], row["urpc_image"], row["duo_image"]
    ))
    write_csv(output / "candidates.csv", candidates, [
        "urpc_split", "duo_split", "urpc_image", "duo_image", "match_type",
        "phash_distance", "confirmed_duplicate",
    ])
    write_csv(output / "summary.csv", summaries, list(summaries[0]))
    write_csv(output / "errors.csv", failed, ["image", "error"])
    write_review_html(output / "review.html", candidates)
    (output / "method.json").write_text(json.dumps({
        "urpc_yaml": str(Path(args.urpc).resolve()),
        "duo_yaml": str(Path(args.duo).resolve()),
        "exact_method": "SHA-256 of original image file bytes",
        "candidate_method": "ImageHash pHash, 64 bits, Hamming distance <= {}".format(args.threshold),
        "note": "pHash candidates require visual confirmation; no dataset files were modified",
    }, indent=2), encoding="utf-8")
    for urpc_split, duo_split in (("train", "test"), ("test", "train")):
        row = next(item for item in summaries if item["urpc_split"] == urpc_split and item["duo_split"] == duo_split)
        target = "duo" if duo_split == "test" else "urpc"
        print("URPC {} vs DUO {}: {} exact pairs, {} near candidates, {} {} test images flagged".format(
            urpc_split, duo_split, row["exact_pairs"], row["near_candidate_pairs"],
            row["{}_images_flagged_total".format(target)], target.upper()
        ))
    print("Reports saved in:", output)
    if failed:
        print("WARNING: {} images could not be decoded; inspect errors.csv before reporting results".format(len(failed)))


if __name__ == "__main__":
    main()
