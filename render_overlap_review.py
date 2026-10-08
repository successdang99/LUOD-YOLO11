"""Render small, self-contained review pages from an existing overlap audit.

Run this on the computer that holds the image paths in candidates.csv:
    python render_overlap_review.py --audit overlap_audit

This reads candidates.csv and the original images. It does not recompute hashes,
alter the datasets, or overwrite any review decisions in candidates.csv.
"""

import argparse
import base64
import csv
import html
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


CRITICAL_GROUPS = (
    ("urpc_train_to_duo_test", "URPC train -> DUO test", "train", "test"),
    ("duo_train_to_urpc_test", "DUO train -> URPC test", "test", "train"),
)


def thumbnail_uri(path, cache):
    if path not in cache:
        if not path.is_file():
            raise FileNotFoundError(
                "Image is missing: {}. Run this on the machine containing the "
                "original datasets, or check the paths in candidates.csv.".format(path)
            )
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((360, 250))
            data = BytesIO()
            image.save(data, format="JPEG", quality=75, optimize=True)
        cache[path] = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return cache[path]


def page_html(title, rows, cache, index_name):
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>{}</title>".format(html.escape(title)),
        "<style>body{font:15px Arial,sans-serif;margin:20px auto;max-width:1100px;padding:0 14px;color:#202124}"
        "article{border-top:1px solid #aaa;padding:14px 0 20px}section{display:grid;grid-template-columns:1fr 1fr;gap:16px}"
        "figure{margin:0;min-width:0}img{display:block;max-width:100%;max-height:250px;object-fit:contain}"
        "figcaption{font-size:12px;overflow-wrap:anywhere;margin-top:6px}"
        "@media(max-width:650px){section{grid-template-columns:1fr}}</style></head><body>",
        "<p><a href='{}'>Back to index</a></p>".format(html.escape(index_name, quote=True)),
        "<h1>{}</h1>".format(html.escape(title)),
        "<p>These are pHash screening candidates. Compare the images and enter yes or no in the "
        "confirmed_duplicate column of candidates.csv. The CSV line number is shown below.</p>",
    ]
    for csv_line, row in rows:
        left = Path(row["urpc_image"])
        right = Path(row["duo_image"])
        parts.append("<article><h2>CSV line {} | {} | pHash distance {}</h2><section>".format(
            csv_line, html.escape(row["match_type"]), html.escape(row["phash_distance"])
        ))
        for label, path in (("URPC2020", left), ("DUO", right)):
            parts.append("<figure><img src='{}' alt='{}'><figcaption><b>{}</b><br>{}</figcaption></figure>".format(
                thumbnail_uri(path, cache), label, label, html.escape(str(path))
            ))
        parts.append("</section></article>")
    parts.append("</body></html>")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="overlap_audit", help="Directory containing candidates.csv")
    parser.add_argument("--per-page", type=int, default=40, help="Candidate pairs per HTML page")
    args = parser.parse_args()
    if args.per_page < 1:
        parser.error("--per-page must be positive")
    audit = Path(args.audit).expanduser().resolve()
    with (audit / "candidates.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(enumerate(csv.DictReader(stream), start=2))

    output = audit / "review_pages"
    output.mkdir(parents=True, exist_ok=True)
    cache = {}
    index = [
        "<!doctype html><html lang='en'><meta charset='utf-8'>",
        "<title>Overlap review pages</title><body style='font:16px Arial,sans-serif;margin:25px'>",
        "<h1>Cross-dataset overlap review</h1>",
        "<p>Images are embedded in small pages, so these pages work without access to file:// URLs.</p>",
    ]
    for prefix, title, urpc_split, duo_split in CRITICAL_GROUPS:
        group = [(line, row) for line, row in rows if row["urpc_split"] == urpc_split
                 and row["duo_split"] == duo_split]
        index.append("<h2>{} ({} candidate pairs)</h2><ul>".format(html.escape(title), len(group)))
        for offset in range(0, len(group), args.per_page):
            page_number = offset // args.per_page + 1
            filename = "{}_{:03d}.html".format(prefix, page_number)
            page = page_html("{} - page {}".format(title, page_number),
                             group[offset:offset + args.per_page], cache, "index.html")
            (output / filename).write_text(page, encoding="utf-8")
            index.append("<li><a href='{}'>Page {} (pairs {}-{})</a></li>".format(
                filename, page_number, offset + 1, min(offset + args.per_page, len(group))
            ))
            print("Wrote", output / filename, flush=True)
        index.append("</ul>")
    index.append("</body></html>")
    (output / "index.html").write_text("\n".join(index), encoding="utf-8")
    print("Open:", output / "index.html")


if __name__ == "__main__":
    main()
