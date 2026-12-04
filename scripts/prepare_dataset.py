#!/usr/bin/env python3
"""Offline dataset preparation for Assignment 2.

Performs strictly model-agnostic, lossless-for-training offline hygiene:
  1. Exports raw image metadata (dimensions, aspect ratio, channels, EXIF/ICC/GPS)
     to `metadata/raw_image_metadata.csv` so Task 1 EDA reflects the original data.
  2. Bakes EXIF orientation into pixels (`-auto-orient`), ensures 3-channel sRGB,
     caps the longest side to MAX_SIZE (default 512px) while preserving aspect ratio
     and never upscaling smaller images (`512x512>`), strips all EXIF/XMP/GPS/ICC
     metadata (`-strip`), and re-encodes as baseline JPEG (`quality=90`).
  3. Verifies every output image and writes `metadata/processed_image_metadata.csv`.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SPLITS = ("train", "val", "test")
IDENTIFY_FMT = (
    "%w\t%h\t%[colorspace]\t%[channels]\t%[orientation]\t"
    "%[profiles]\t%[EXIF:GPSLatitude]\t%[profile:icc]\n"
)


def collect_images(root: Path) -> list[tuple[str, str, Path]]:
    items: list[tuple[str, str, Path]] = []
    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for img in sorted(class_dir.iterdir()):
                if img.is_file() and img.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    items.append((split, class_dir.name, img))
    return items


def inspect_image(item: tuple[str, str, Path], root: Path) -> dict[str, object]:
    split, cls, path = item
    out = subprocess.check_output(
        ["magick", "identify", "-ping", "-format", IDENTIFY_FMT, str(path)],
        stderr=subprocess.DEVNULL,
        text=True,
    )
    # Use the first line in case of multi-frame/MPF JPEGs
    line = out.splitlines()[0]
    parts = line.split("\t")
    while len(parts) < 8:
        parts.append("")
    w_s, h_s, colorspace, channels, orientation, profiles, gps_lat, icc = parts[:8]
    w, h = int(w_s), int(h_s)
    profile_list = [p.strip().lower() for p in profiles.split(",") if p.strip()]
    return {
        "split": split,
        "class": cls,
        "filename": path.name,
        "rel_path": str(path.relative_to(root)),
        "bytes": path.stat().st_size,
        "width": w,
        "height": h,
        "aspect_ratio": round(w / h, 4) if h else 0.0,
        "colorspace": colorspace,
        "channels": channels,
        "orientation": orientation,
        "profiles": profiles,
        "has_exif": "exif" in profile_list,
        "has_gps": bool(gps_lat.strip()),
        "icc_profile": icc.strip(),
    }


def write_metadata_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "class",
        "filename",
        "rel_path",
        "bytes",
        "width",
        "height",
        "aspect_ratio",
        "colorspace",
        "channels",
        "orientation",
        "profiles",
        "has_exif",
        "has_gps",
        "icc_profile",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def process_one(path: Path, max_size: int, quality: int) -> None:
    tmp_path = path.with_suffix(".tmp.jpg")
    # Limit ImageMagick internal threads to 1 when parallelizing across files
    cmd = [
        "magick",
        "-limit",
        "thread",
        "1",
        f"{path}[0]",  # first image frame (avoids MPF embedded thumbnails)
        "-auto-orient",
        "-colorspace",
        "sRGB",
        "-type",
        "TrueColor",
        "-resize",
        f"{max_size}x{max_size}>",
        "-strip",
        "-interlace",
        "None",
        "-sampling-factor",
        "4:2:0",
        "-quality",
        str(quality),
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.replace(tmp_path, path)


def summarize(label: str, rows: list[dict[str, object]]) -> None:
    total_bytes = sum(int(r["bytes"]) for r in rows)
    ws = sorted(int(r["width"]) for r in rows)
    hs = sorted(int(r["height"]) for r in rows)
    n = len(rows)
    exif_n = sum(1 for r in rows if r["has_exif"])
    gps_n = sum(1 for r in rows if r["has_gps"])
    prof_n = sum(1 for r in rows if r["profiles"])
    print(f"=== {label} ({n} images) ===")
    print(f"  Total size : {total_bytes / (1024 * 1024):.2f} MB (avg {total_bytes / n / 1024:.1f} KB/img)")
    print(f"  Width  px  : min={ws[0]}, median={ws[n // 2]}, max={ws[-1]}")
    print(f"  Height px  : min={hs[0]}, median={hs[n // 2]}, max={hs[-1]}")
    print(f"  Metadata   : {prof_n} with any profile, {exif_n} with EXIF, {gps_n} with GPS")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset images offline.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Dataset root directory")
    parser.add_argument("--max-size", type=int, default=512, help="Max width/height in px (aspect ratio preserved)")
    parser.add_argument("--quality", type=int, default=90, help="JPEG quality (1-100)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="Parallel workers")
    args = parser.parse_args()

    root = args.root.resolve()
    items = collect_images(root)
    if not items:
        raise SystemExit(f"No images found under {root}")

    raw_csv = root / "metadata" / "raw_image_metadata.csv"
    proc_csv = root / "metadata" / "processed_image_metadata.csv"

    print(f"Inspecting {len(items)} images with {args.workers} workers...")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        raw_rows = list(ex.map(lambda it: inspect_image(it, root), items))

    if not raw_csv.exists():
        write_metadata_csv(raw_rows, raw_csv)
        print(f"Saved raw metadata snapshot to {raw_csv.relative_to(root)}")
    else:
        print(f"Keeping existing raw metadata snapshot at {raw_csv.relative_to(root)}")

    summarize("BEFORE", raw_rows)

    print(f"Processing {len(items)} images (max_size={args.max_size}px, quality={args.quality})...")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(lambda it: process_one(it[2], args.max_size, args.quality), items))

    print("Verifying processed images...")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        proc_rows = list(ex.map(lambda it: inspect_image(it, root), items))

    write_metadata_csv(proc_rows, proc_csv)
    print(f"Saved processed metadata to {proc_csv.relative_to(root)}")
    summarize("AFTER", proc_rows)

    # Sanity assertions
    assert len(proc_rows) == len(raw_rows), "Image count mismatch!"
    bad_size = [r["rel_path"] for r in proc_rows if int(r["width"]) > args.max_size or int(r["height"]) > args.max_size]
    bad_meta = [r["rel_path"] for r in proc_rows if r["profiles"]]
    bad_cs = [r["rel_path"] for r in proc_rows if r["colorspace"] != "sRGB"]
    assert not bad_size, f"Images exceeding max_size: {bad_size[:5]}"
    assert not bad_meta, f"Images still containing metadata: {bad_meta[:5]}"
    assert not bad_cs, f"Non-sRGB images: {bad_cs[:5]}"
    print("All verification checks passed!")


if __name__ == "__main__":
    main()
