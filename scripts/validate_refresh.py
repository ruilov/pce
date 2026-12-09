#!/usr/bin/env python3
"""Validate downloaded BEA tables before promoting them to the repository."""

import argparse
import csv
from pathlib import Path
import sys

from build_site import HIERARCHY, METADATA, MONTH_PATTERN, NOMINAL, PRICE, ROOT, value_number

sys.path.insert(0, str(ROOT))
from download import TABLES, build_hierarchy_rows, read_csv

REQUIRED = {
    PRICE: ("DPCERG", "DPCCRG"),
    NOMINAL: ("DPCERC", "DPCCRC", "DFXARC", "DGOERC", "DELGRC"),
}


def read_table(path):
    keys = set()
    series = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        required = {"LineNumber", "SeriesCode", "TimePeriod", "DataValue"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(f"{path.name}: missing observation fields")
        for row in rows:
            line, code, period = (row[key].strip() for key in ("LineNumber", "SeriesCode", "TimePeriod"))
            if not line.isdecimal() or not code or not MONTH_PATTERN.fullmatch(period):
                raise ValueError(f"{path.name}: invalid observation key")
            key = (line, code, period)
            if key in keys:
                raise ValueError(f"{path.name}: repeated observation {key}")
            keys.add(key)
            number = value_number(row["DataValue"])
            if number is not None:
                values = series.setdefault(code, {})
                if values.setdefault(period, number) != number:
                    raise ValueError(f"{path.name}: conflicting numeric values for {code} {period}")
    return keys, series


def previous_month(period):
    year, month = map(int, period.split("M"))
    return f"{year - 1}M12" if month == 1 else f"{year}M{month - 1:02d}"


def validate(candidate, baseline, target):
    if not MONTH_PATTERN.fullmatch(target):
        raise ValueError("Expected a reporting month in YYYY-MM format")
    hierarchy = read_csv(candidate / HIERARCHY)
    expected_hierarchy = build_hierarchy_rows(read_csv(candidate / METADATA), TABLES, "U20405")
    expected_hierarchy = [{key: str(value) if value is not None else "" for key, value in row.items()}
                          for row in expected_hierarchy]
    if hierarchy != expected_hierarchy:
        raise ValueError("Hierarchy does not match the paired BEA metadata")
    old_hierarchy = read_csv(baseline / HIERARCHY)
    columns = ("LineNumber", "ParentLineNumber", "Path", "SeriesCode")
    structure = lambda rows: {tuple(row[key] for key in columns) for row in rows}
    if structure(hierarchy) != structure(old_hierarchy):
        raise ValueError("Hierarchy structure changed; review the data vintage before publishing")

    latest = {}
    for name, required in REQUIRED.items():
        old_keys, old_series = read_table(baseline / name)
        keys, series = read_table(candidate / name)
        missing = old_keys - keys
        if missing:
            raise ValueError(f"{name}: {len(missing)} historical observations disappeared, including {min(missing)}")
        for code, prior in old_series.items():
            missing_values = prior.keys() - series.get(code, {}).keys()
            if missing_values:
                raise ValueError(f"{name}: numeric history disappeared for {code} at {min(missing_values)}")

        root = required[0]
        old_end = max(old_series[root])
        new_end = max(series[root])
        latest[name] = new_end
        if new_end < target:
            raise ValueError(f"{name}: headline data ends in {new_end}, expected at least {target}")
        expected_codes = {code for code, values in old_series.items()
                          if old_end in values and previous_month(old_end) in values}
        period = new_end
        while period > old_end:
            missing_codes = sorted(code for code in expected_codes if period not in series.get(code, {}))
            if missing_codes:
                raise ValueError(f"{name}: {period} is missing recent series {', '.join(missing_codes[:10])}")
            period = previous_month(period)

        for period in {target, new_end} | {m for m in series[root] if m > old_end}:
            values = [series.get(code, {}).get(period) for code in required]
            if any(value is None or value <= 0 for value in values):
                raise ValueError(f"{name}: {period} is missing a positive headline or core input")
            if name == NOMINAL:
                headline, core, food, energy_goods, energy_services = values
                if abs(headline - core - food - energy_goods - energy_services) > 5:
                    raise ValueError(f"{name}: {period} failed the core expenditure identity")

    if len(set(latest.values())) != 1:
        raise ValueError(f"Monthly vintages differ: {latest}")
    return next(iter(latest.values())).replace("M", "-")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("month")
    parser.add_argument("--baseline", type=Path, default=ROOT)
    args = parser.parse_args()
    if len(args.month) != 7 or args.month[4] != "-":
        parser.error("month must use YYYY-MM")
    print(f"Validated price and expenditure data through {validate(args.candidate, args.baseline, args.month.replace('-', 'M'))}")


if __name__ == "__main__":
    main()
