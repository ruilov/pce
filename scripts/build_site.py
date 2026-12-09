#!/usr/bin/env python3
"""Build the Cloudflare site's public assets from a single BEA data vintage."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PRICE = "NIUnderlyingDetail_U20404_freq-M_year-ALL.csv"
NOMINAL = "NIUnderlyingDetail_U20405_freq-M_year-ALL.csv"
HIERARCHY = "NIUnderlyingDetail_hierarchy.csv"
METADATA = "NIUnderlyingDetail_APIDatasetMetaData.csv"
DATA_FILES = (PRICE, NOMINAL, HIERARCHY)
RAW_FILES = (*DATA_FILES, METADATA)
CSV_FIELDS = ("SeriesCode", "TimePeriod", "DataValue")
ASSET_LIMIT = 25 * 1024 * 1024
DATA_DIRECTORY_TAG = '<meta name="pce-data-directory" id="pce-data-directory" content="./">'
MONTH_PATTERN = re.compile(r"\d{4}M(?:0[1-9]|1[0-2])")


def value_number(text):
    try:
        value = float(text.strip().replace(",", ""))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def compact_table(source, target, root_code):
    months = set()
    with source.open(newline="", encoding="utf-8-sig") as raw, target.open("w", newline="", encoding="utf-8") as output:
        rows = csv.DictReader(raw)
        if not set(CSV_FIELDS).issubset(rows.fieldnames or []):
            raise ValueError(f"{source.name} is missing required columns")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(CSV_FIELDS)
        for row in rows:
            code, period, value = (row[field] for field in CSV_FIELDS)
            writer.writerow((code, period, value))
            if code == root_code and MONTH_PATTERN.fullmatch(period) and value_number(value) is not None:
                months.add(period)
    if not months:
        raise ValueError(f"{source.name} has no valid {root_code} observations")
    return months


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one {old!r} in the site template")
    return source.replace(old, new)


def source_commit():
    return os.environ.get("WORKERS_CI_COMMIT_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def build(data_dir, output):
    output.mkdir(parents=True)
    data = output / "data"
    data.mkdir()
    prices = compact_table(data_dir / PRICE, data / PRICE, "DPCERG")
    nominal = compact_table(data_dir / NOMINAL, data / NOMINAL, "DPCERC")
    with (data_dir / HIERARCHY).open(newline="", encoding="utf-8-sig") as f:
        hierarchy = csv.DictReader(f)
        if not any(row.get("LineNumber") == "1" and row.get("SeriesCode") == "DPCERC" for row in hierarchy):
            raise ValueError("The hierarchy is missing the PCE root")
    shutil.copyfile(data_dir / HIERARCHY, data / HIERARCHY)
    if not (prices & nominal):
        raise ValueError("Price and spending tables have no common root months")
    period = max(prices & nominal)
    file_hashes = {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in DATA_FILES}
    digest = hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()
    versioned = data / digest
    versioned.mkdir()
    for name in DATA_FILES:
        (data / name).rename(versioned / name)

    html = replace_once((ROOT / "index.htm").read_text(), DATA_DIRECTORY_TAG,
                        DATA_DIRECTORY_TAG.replace('"./"', f'"./data/{digest}/"'))
    (output / "index.html").write_text(html)
    methodology = replace_once((ROOT / "methodology.html").read_text(), 'href="index.htm"', 'href="./"')
    (output / "methodology.html").write_text(methodology)
    shutil.copyfile(ROOT / "core_non_housing.json", output / "core_non_housing.json")
    (output / "_headers").write_text("/data/*\n  Cache-Control: public, max-age=31536000, immutable\n")
    marker = {
        "sourceCommit": source_commit(),
        "latestMonth": period.replace("M", "-"),
        "dataDigest": digest,
        "assets": {f"data/{digest}/{name}": file_hashes[name] for name in DATA_FILES},
    }
    (output / "release.json").write_text(json.dumps(marker, indent=2) + "\n")
    for path in output.rglob("*"):
        if path.is_file() and not 0 < path.stat().st_size <= ASSET_LIMIT:
            raise ValueError(f"Empty or oversized asset: {path.relative_to(output)}")
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    target = ROOT / "dist"
    with tempfile.TemporaryDirectory(prefix="pce-build-", dir=ROOT) as temp:
        staged = Path(temp) / "dist"
        marker = build(args.data_dir, staged)
        if target.exists():
            shutil.rmtree(target)
        staged.rename(target)
    print(f"Built {target} through {marker['latestMonth']} ({marker['dataDigest'][:12]})")


if __name__ == "__main__":
    main()
