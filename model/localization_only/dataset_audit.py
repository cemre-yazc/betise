
"""Audit BeTiSe localization datasets against generation plans.

From repository root:
    python -m model.localization_only.dataset_audit --split train --require-complete
    python -m model.localization_only.dataset_audit --split validation --require-complete
    python -m model.localization_only.dataset_audit --split all --require-complete

Read-only: does not alter plans, Parquet files, or checkpoints.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .generation_runner import (
    LENGTH_RANGES, RUNNER_VERSION, SHAPES, CHANGES, SPLITS, load_jobs,
)

EVENT_LABELS = {
    "point_anomaly": "point_anom_label",
    "collective_anomaly": "collect_anom_label",
    "contextual_anomaly": "context_anom_label",
    "mean_shift": "mean_shift_label",
    "variance_shift": "variance_shift_label",
    "trend_shift": "trend_shift_label",
}
BREAK_FEATURES = {"mean_shift", "variance_shift", "trend_shift"}
LOCALIZATION_FEATURES = tuple(EVENT_LABELS)
BALANCE_GROUPS = (*LOCALIZATION_FEATURES, "no_localization")
EXPECTED_BALANCE = {"train": 6000, "validation": 1200}
COMMON_COLUMNS = {
    "series_id", "time", "data", "length", "base_components",
    "feature_components", "is_stationary", "combination_size", "generation_seed",
}


def parse_json(value, name, ident, expected_type):
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{ident}: invalid JSON in {name}") from exc
    if not isinstance(parsed, expected_type):
        raise ValueError(f"{ident}: wrong metadata type in {name}")
    return parsed


def constant_value(series, column, ident):
    if column not in series.columns:
        raise ValueError(f"{ident}: missing column {column}")
    values = series[column]
    if values.isna().any() or values.astype(str).nunique() != 1:
        raise ValueError(f"{ident}: inconsistent {column} metadata")
    return values.iloc[0]


def metadata_entry(series, column, feature, ident):
    record = parse_json(
        constant_value(series, column, ident), column, ident, dict,
    )
    if feature not in record:
        raise ValueError(f"{ident}: {column} missing key {feature}")
    return record[feature]


def check_break(series, feature, labels, ident):
    n = len(labels)
    column = EVENT_LABELS[feature]
    if (
        np.any(labels < 0) or np.any(labels != np.rint(labels))
        or labels[0] != 0
    ):
        raise ValueError(f"{ident}: {column} must start at 0 and be nonnegative integers")

    differences = np.diff(labels)
    if not np.isin(differences, (0, 1)).all():
        raise ValueError(f"{ident}: {column} must advance only by 0 or 1")

    transitions = (np.flatnonzero(differences == 1) + 1).tolist()
    recorded = metadata_entry(series, "break_indices", feature, ident)
    if not isinstance(recorded, list) or any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in recorded
    ):
        raise ValueError(f"{ident}: invalid break_indices[{feature}]")
    breaks = sorted(int(value) for value in recorded)
    if not breaks or transitions != breaks:
        raise ValueError(
            f"{ident}: {feature} label transitions {transitions} != metadata {breaks}"
        )
    if not all(int(0.1 * n) <= pos < int(0.9 * n) for pos in breaks):
        raise ValueError(f"{ident}: {feature} break outside safe range: {breaks}")
    if any(b - a < 0.1 * n for a, b in zip(breaks, breaks[1:])):
        raise ValueError(f"{ident}: {feature} breaks violate minimum distance")
    if int(labels[-1]) != len(breaks):
        raise ValueError(f"{ident}: {feature} final regime count mismatch")

    if "break_count" in series.columns:
        count_map = parse_json(
            constant_value(series, "break_count", ident),
            "break_count", ident, dict,
        )
        if feature in count_map and int(count_map[feature]) != len(breaks):
            raise ValueError(f"{ident}: {feature} break_count disagrees with indices")


def check_anomaly(series, feature, labels, ident):
    n = len(labels)
    column = EVENT_LABELS[feature]
    if not np.isin(labels, (0, 1)).all() or not np.any(labels == 1):
        raise ValueError(f"{ident}: {column} must be a nonempty binary mask")

    recorded = metadata_entry(series, "anomaly_indices", feature, ident)
    expected = np.zeros(n, dtype=np.int8)
    if feature == "point_anomaly":
        if not isinstance(recorded, list) or not recorded:
            raise ValueError(f"{ident}: invalid point anomaly indices")
        for pos in recorded:
            if isinstance(pos, bool) or not isinstance(pos, (int, np.integer)):
                raise ValueError(f"{ident}: invalid point anomaly index: {pos!r}")
            if not 0 <= pos < n:
                raise ValueError(f"{ident}: point anomaly index outside series: {pos}")
            expected[pos] = 1
    else:
        if not isinstance(recorded, dict):
            raise ValueError(f"{ident}: {feature} requires start/end metadata")
        starts, ends = recorded.get("starts"), recorded.get("ends")
        if (
            not isinstance(starts, list) or not isinstance(ends, list)
            or not starts or len(starts) != len(ends)
        ):
            raise ValueError(f"{ident}: malformed {feature} intervals")
        for start, end in zip(starts, ends):
            if (
                isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, (int, np.integer))
                or not isinstance(end, (int, np.integer))
                or not (0 <= start < end <= n)
            ):
                raise ValueError(f"{ident}: invalid {feature} interval [{start}, {end})")
            expected[start:end] = 1

    if not np.array_equal(expected, labels.astype(np.int8)):
        mismatch = np.flatnonzero(expected != labels)[:5].tolist()
        raise ValueError(f"{ident}: {feature} labels disagree with anomaly_indices at {mismatch}")


def inspect_subtypes(series, job, sid, feature, column, assignments, allowed):
    ident = f"{job['id']}/series_id={sid}"
    actual = metadata_entry(series, column, feature, ident)
    if (
        not isinstance(actual, list) or not actual
        or any(not isinstance(item, str) or item not in allowed for item in actual)
    ):
        raise ValueError(f"{ident}: invalid {column}: {actual!r}")
    planned = assignments[sid - 1]
    valid = (
        len(actual) >= 2 and len(set(actual)) >= 2
        if planned == "mixed" else set(actual) == {planned}
    )
    if not valid:
        raise ValueError(f"{ident}: planned {feature}={planned}, generated {actual}")
    return actual


def inspect_series(series, job, sid):
    ident = f"{job['id']}/series_id={sid}"
    series = series.sort_values("time")
    n = len(series)
    low, high = LENGTH_RANGES[job["length"]]
    if not low <= n <= high:
        raise ValueError(f"{ident}: length {n} outside [{low}, {high}]")
    time = pd.to_numeric(series["time"], errors="coerce").to_numpy(float)
    if not np.array_equal(time, np.arange(n)):
        raise ValueError(f"{ident}: time must be consecutive from 0 to {n-1}")
    if not pd.to_numeric(series["length"], errors="coerce").eq(n).all():
        raise ValueError(f"{ident}: incorrect length metadata")
    data = pd.to_numeric(series["data"], errors="coerce").to_numpy(float)
    if not np.isfinite(data).all():
        raise ValueError(f"{ident}: nonfinite signal values")

    for col, expected in (
        ("base_components", job["bases"]),
        ("feature_components", job["features"]),
    ):
        actual = parse_json(constant_value(series, col, ident), col, ident, list)
        if Counter(actual) != Counter(expected):
            raise ValueError(f"{ident}: {col} differs from plan")

    for col, expected in (
        ("combination_size", len(job["bases"]) + len(job["features"])),
        ("generation_seed", job["seed"]),
    ):
        if not pd.to_numeric(series[col], errors="coerce").eq(expected).all():
            raise ValueError(f"{ident}: incorrect {col}")
    if not pd.to_numeric(series["is_stationary"], errors="coerce").isin((0, 1)).all():
        raise ValueError(f"{ident}: invalid is_stationary")

    features = set(job["features"])
    for feature, column in EVENT_LABELS.items():
        if feature not in features:
            # Absent features may have no column, NaNs, or an all-zero column.
            if column in series.columns:
                absent = pd.to_numeric(series[column], errors="coerce").dropna()
                if not absent.eq(0).all():
                    raise ValueError(f"{ident}: unexpected {feature} positive labels")
            continue
        if column not in series.columns:
            raise ValueError(f"{ident}: missing localization column {column}")
        labels = pd.to_numeric(series[column], errors="coerce").to_numpy(float)
        if not np.isfinite(labels).all():
            raise ValueError(f"{ident}: nonfinite {column}")
        if feature in BREAK_FEATURES:
            check_break(series, feature, labels, ident)
        else:
            check_anomaly(series, feature, labels, ident)

    result = {"shapes": [], "changes": [], "balance": Counter()}
    for feature in LOCALIZATION_FEATURES:
        if feature in features:
            result["balance"][feature] += 1
    if not features.intersection(LOCALIZATION_FEATURES):
        result["balance"]["no_localization"] += 1

    if "collective_anomaly" in features:
        result["shapes"] = inspect_subtypes(
            series, job, sid, "collective_anomaly", "anomaly_shapes",
            job["collective"], SHAPES,
        )
    if "trend_shift" in features:
        result["changes"] = inspect_subtypes(
            series, job, sid, "trend_shift", "trend_shift_change_types",
            job["trend"], CHANGES,
        )
    return result


def audit_job(job):
    output = job["output"]
    if not output.exists():
        return None
    if not output.is_dir() or not any(output.iterdir()):
        raise ValueError(f"{job['id']}: empty or invalid output directory")
    summary_path = output / "request_summary.json"
    shards = sorted(output.rglob("part-*.parquet"))
    if not summary_path.is_file() or not shards:
        raise ValueError(f"{job['id']}: missing summary or shards")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{job['id']}: invalid summary JSON") from exc

    expectations = {
        "runner_version": RUNNER_VERSION,
        "total_series": job["quota"],
        "seed": job["seed"],
        "base_components": job["bases"],
        "feature_components": job["features"],
        "length_category": job["length"],
        "collective_variants": job["collective"],
        "trend_variants": job["trend"],
        "shard_count": len(shards),
    }
    for key, expected in expectations.items():
        if summary.get(key) != expected:
            raise ValueError(f"{job['id']}: summary mismatch for {key}")

    result = {
        "n_series": 0, "balance": Counter(),
        "shape_series": Counter(), "shape_events": Counter(),
        "trend_series": Counter(), "trend_events": Counter(),
    }
    seen = set()
    for shard in shards:
        frame = pd.read_parquet(shard)
        missing = COMMON_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"{job['id']}: missing {sorted(missing)} in {shard}")
        if frame.empty or frame["series_id"].isna().any():
            raise ValueError(f"{job['id']}: empty shard or missing series IDs in {shard}")
        for sid, series in frame.groupby("series_id", sort=False):
            if isinstance(sid, bool) or int(sid) != sid:
                raise ValueError(f"{job['id']}: invalid series ID {sid}")
            sid = int(sid)
            if not 1 <= sid <= job["quota"] or sid in seen:
                raise ValueError(f"{job['id']}: duplicate/unexpected series ID {sid}")
            seen.add(sid)
            observed = inspect_series(series, job, sid)
            result["n_series"] += 1
            result["balance"].update(observed["balance"])
            for key, series_key, event_key in (
                ("shapes", "shape_series", "shape_events"),
                ("changes", "trend_series", "trend_events"),
            ):
                if observed[key]:
                    result[series_key].update(set(observed[key]))
                    result[event_key].update(observed[key])
    if seen != set(range(1, job["quota"] + 1)):
        raise ValueError(f"{job['id']}: expected {job['quota']} series, found {len(seen)}")
    return result


def print_subtype_report(name, series_counts, event_counts, order):
    if not series_counts:
        return
    print(f"  {name} (series containing subtype / events):")
    for key in order:
        print(f"    {key:32s} {series_counts[key]:5d} / {event_counts[key]:5d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=(*SPLITS, "all"))
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--max-jobs", type=int)
    args = parser.parse_args()
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("--max-jobs must be positive")

    selected = SPLITS if args.split == "all" else (args.split,)
    overall = Counter()
    errors = []
    for split in selected:
        all_jobs = load_jobs(split)
        jobs = all_jobs if args.max_jobs is None else all_jobs[:args.max_jobs]
        split_stats = Counter()
        balanced = Counter()
        by_length = defaultdict(lambda: {
            "shapes": Counter(), "shape_events": Counter(),
            "trends": Counter(), "trend_events": Counter(),
        })
        print(f"\n{split.upper()} — {len(jobs)} planned jobs")
        for job in jobs:
            split_stats["planned_jobs"] += 1
            split_stats["planned_series"] += job["quota"]
            try:
                result = audit_job(job)
                if result is None:
                    split_stats["missing_jobs"] += 1
                    split_stats["missing_series"] += job["quota"]
                    continue
                split_stats["checked_jobs"] += 1
                split_stats["checked_series"] += result["n_series"]
                balanced.update(result["balance"])
                counters = by_length[job["length"]]
                for dest, source in (
                    ("shapes", "shape_series"),
                    ("shape_events", "shape_events"),
                    ("trends", "trend_series"),
                    ("trend_events", "trend_events"),
                ):
                    counters[dest].update(result[source])
            except Exception as exc:
                split_stats["failed_jobs"] += 1
                errors.append(f"{split}/{job['length']}/{job['id']}: {exc}")

        print(
            f"  Validated: {split_stats['checked_series']} / "
            f"{split_stats['planned_series']} series; "
            f"{split_stats['checked_jobs']} / {split_stats['planned_jobs']} jobs"
        )
        print(
            f"  Missing: {split_stats['missing_jobs']} jobs; "
            f"Invalid: {split_stats['failed_jobs']} jobs"
        )
        print("  Localization series counts:")
        for key in BALANCE_GROUPS:
            print(f"    {key:24s} {balanced[key]:6d}")

        full_check = args.max_jobs is None
        if full_check and not (
            split_stats["missing_jobs"] or split_stats["failed_jobs"]
        ):
            expected = EXPECTED_BALANCE[split]
            for key in BALANCE_GROUPS:
                if balanced[key] != expected:
                    errors.append(
                        f"{split}: {key} count={balanced[key]}, expected={expected}"
                    )
            if split_stats["checked_series"] != (30000 if split == "train" else 6000):
                errors.append(f"{split}: unexpected total series count")
            if all(balanced[key] == expected for key in BALANCE_GROUPS):
                print(f"  EXACT LOCALIZATION BALANCE PASSED ({expected} each)")
        else:
            print("  Balance check deferred (partial or invalid job set)")

        for length in LENGTH_RANGES:
            group = by_length[length]
            if group["shapes"] or group["trends"]:
                print(f"  {length.upper()}")
                print_subtype_report(
                    "Collective anomaly", group["shapes"], group["shape_events"], SHAPES,
                )
                print_subtype_report(
                    "Trend shift", group["trends"], group["trend_events"], CHANGES,
                )
        overall.update(split_stats)

    print("\n=== OVERALL AUDIT ===")
    print(
        f"Jobs: {overall['checked_jobs']} / {overall['planned_jobs']} | "
        f"Series: {overall['checked_series']} / {overall['planned_series']} | "
        f"Missing jobs: {overall['missing_jobs']} | "
        f"Invalid jobs: {overall['failed_jobs']}"
    )
    if errors:
        for message in errors[:15]:
            print("FAIL:", message)
        if len(errors) > 15:
            print(f"... and {len(errors)-15} more errors")
    if errors or (args.require_complete and overall["missing_jobs"]):
        raise SystemExit(1)
    if overall["missing_jobs"]:
        print("PARTIAL AUDIT PASSED; some planned jobs are missing.")
    elif args.max_jobs is not None:
        print("SELECTED JOBS AUDIT PASSED; full balance not checked.")
    else:
        print("FULL DATASET AUDIT PASSED — labels, metadata, and series balance.")


if __name__ == "__main__":
    main()
