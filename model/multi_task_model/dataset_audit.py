
"""Audit the controlled BeTiSe training and validation datasets.

Run from the repository root:

    python -m model.dataset_audit --split train
    python -m model.dataset_audit --split validation
    python -m model.dataset_audit --split all --require-complete

Reads existing data. Does not create reports or modify datasets.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .generation_runner import (
    LENGTH_RANGES,
    RUNNER_VERSION,
    SHAPES,
    CHANGES,
    SPLITS,
    load_jobs,
)


EVENT_LABELS = {
    "point_anomaly": "point_anom_label",
    "collective_anomaly": "collect_anom_label",
    "contextual_anomaly": "context_anom_label",
    "mean_shift": "mean_shift_label",
    "variance_shift": "variance_shift_label",
    "trend_shift": "trend_shift_label",
}

BREAK_FEATURES = {
    "mean_shift",
    "variance_shift",
    "trend_shift",
}

COMMON_COLUMNS = {
    "series_id",
    "time",
    "data",
    "length",
    "base_components",
    "feature_components",
    "is_stationary",
    "combination_size",
    "generation_seed",
}


# ============================================================
# METADATA HELPERS
# ============================================================

def parse_json(value, name, ident, expected_type):
    try:
        result = (
            json.loads(value)
            if isinstance(value, str)
            else value
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{ident}: invalid JSON in {name}"
        ) from exc

    if not isinstance(result, expected_type):
        raise ValueError(
            f"{ident}: wrong metadata type in {name}"
        )

    return result


def constant_value(series, column, ident):
    """Return metadata shared by every timestep."""

    if column not in series.columns:
        raise ValueError(
            f"{ident}: missing column {column}"
        )

    values = series[column]

    if (
        values.isna().any()
        or values.astype(str).nunique() != 1
    ):
        raise ValueError(
            f"{ident}: inconsistent {column} metadata"
        )

    return values.iloc[0]


# ============================================================
# SUBTYPE VERIFICATION
# ============================================================

def inspect_subtypes(
    series,
    job,
    sid,
    feature,
    column,
    assignments,
    allowed,
):
    """Compare actual event types with the planned assignment."""

    ident = f"{job['id']}/series_id={sid}"

    metadata = parse_json(
        constant_value(series, column, ident),
        column,
        ident,
        dict,
    )

    actual = metadata.get(feature)

    if (
        not isinstance(actual, list)
        or not actual
        or any(
            not isinstance(value, str)
            or value not in allowed
            for value in actual
        )
    ):
        raise ValueError(
            f"{ident}: invalid {column}: {actual!r}"
        )

    # The runner assigns series_id = position + 1.
    planned = assignments[sid - 1]

    if planned == "mixed":
        valid = (
            len(actual) >= 2
            and len(set(actual)) >= 2
        )
    else:
        valid = set(actual) == {planned}

    if not valid:
        raise ValueError(
            f"{ident}: planned {feature}={planned}, "
            f"generated {actual}"
        )

    return actual


# ============================================================
# SERIES VALIDATION
# ============================================================

def inspect_series(series, job, sid):
    """Validate one complete generated time series."""

    ident = f"{job['id']}/series_id={sid}"

    series = series.sort_values("time")
    n = len(series)

    low, high = LENGTH_RANGES[job["length"]]

    if not low <= n <= high:
        raise ValueError(
            f"{ident}: length {n} outside [{low}, {high}]"
        )

    if (
        series["time"].isna().any()
        or not series["time"].is_unique
    ):
        raise ValueError(
            f"{ident}: missing or duplicate time values"
        )

    recorded_length = pd.to_numeric(
        series["length"],
        errors="coerce",
    )

    if not recorded_length.eq(n).all():
        raise ValueError(
            f"{ident}: incorrect length metadata"
        )

    values = pd.to_numeric(
        series["data"],
        errors="coerce",
    ).to_numpy(float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{ident}: nonfinite signal values"
        )

    # --------------------------------------------------------
    # Base and feature components
    # --------------------------------------------------------

    for column, expected in (
        ("base_components", job["bases"]),
        ("feature_components", job["features"]),
    ):
        recorded = parse_json(
            constant_value(series, column, ident),
            column,
            ident,
            list,
        )

        if Counter(recorded) != Counter(expected):
            raise ValueError(
                f"{ident}: {column} differs from plan"
            )

    # --------------------------------------------------------
    # General metadata
    # --------------------------------------------------------

    expected_size = (
        len(job["bases"])
        + len(job["features"])
    )

    for column, expected in (
        ("combination_size", expected_size),
        ("generation_seed", job["seed"]),
    ):
        recorded = pd.to_numeric(
            series[column],
            errors="coerce",
        )

        if not recorded.eq(expected).all():
            raise ValueError(
                f"{ident}: incorrect {column}"
            )

    stationary = pd.to_numeric(
        series["is_stationary"],
        errors="coerce",
    )

    if not stationary.isin((0, 1)).all():
        raise ValueError(
            f"{ident}: invalid is_stationary"
        )

    # --------------------------------------------------------
    # Localization labels
    # --------------------------------------------------------

    for feature in job["features"]:

        column = EVENT_LABELS.get(feature)

        if column is None:
            continue

        if column not in series.columns:
            raise ValueError(
                f"{ident}: missing localization label "
                f"{column}"
            )

        labels = pd.to_numeric(
            series[column],
            errors="coerce",
        ).to_numpy(float)

        if not np.isfinite(labels).all():
            raise ValueError(
                f"{ident}: nonfinite {column}"
            )

        if feature in BREAK_FEATURES:

            if (
                np.any(labels < 0)
                or np.any(labels != np.round(labels))
                or np.any(np.diff(labels) < 0)
                or not np.any(np.diff(labels) > 0)
            ):
                raise ValueError(
                    f"{ident}: invalid break regime "
                    f"labels in {column}"
                )

        else:

            if (
                not np.isin(labels, (0, 1)).all()
                or not np.any(labels == 1)
            ):
                raise ValueError(
                    f"{ident}: invalid anomaly mask "
                    f"in {column}"
                )

    # --------------------------------------------------------
    # Collective and trend subtypes
    # --------------------------------------------------------

    result = {
        "shapes": [],
        "changes": [],
    }

    if "collective_anomaly" in job["features"]:
        result["shapes"] = inspect_subtypes(
            series,
            job,
            sid,
            "collective_anomaly",
            "anomaly_shapes",
            job["collective"],
            SHAPES,
        )

    if "trend_shift" in job["features"]:
        result["changes"] = inspect_subtypes(
            series,
            job,
            sid,
            "trend_shift",
            "trend_shift_change_types",
            job["trend"],
            CHANGES,
        )

    return result


# ============================================================
# JOB VALIDATION
# ============================================================

def audit_job(job):
    """Audit one job, including its summary and Parquet shards."""

    output = job["output"]

    if not output.exists():
        return None

    if (
        not output.is_dir()
        or not any(output.iterdir())
    ):
        raise ValueError(
            f"{job['id']}: empty or invalid output directory"
        )

    summary_path = (
        output / "request_summary.json"
    )

    shards = sorted(
        output.rglob("part-*.parquet")
    )

    if not summary_path.is_file() or not shards:
        raise ValueError(
            f"{job['id']}: missing summary or shards"
        )

    try:
        summary = json.loads(
            summary_path.read_text(
                encoding="utf-8"
            )
        )

    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"{job['id']}: invalid summary JSON"
        ) from exc

    # --------------------------------------------------------
    # Summary consistency
    # --------------------------------------------------------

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
            raise ValueError(
                f"{job['id']}: summary mismatch "
                f"for {key}"
            )

    # --------------------------------------------------------
    # Actual series
    # --------------------------------------------------------

    seen = set()

    result = {
        "n_series": 0,
        "shape_series": Counter(),
        "shape_events": Counter(),
        "trend_series": Counter(),
        "trend_events": Counter(),
    }

    for shard in shards:

        frame = pd.read_parquet(shard)

        missing = COMMON_COLUMNS - set(
            frame.columns
        )

        if missing:
            raise ValueError(
                f"{job['id']}: missing columns "
                f"{sorted(missing)}"
            )

        if (
            frame.empty
            or frame["series_id"].isna().any()
        ):
            raise ValueError(
                f"{job['id']}: empty shard "
                "or missing series IDs"
            )

        for sid, series in frame.groupby(
            "series_id",
            sort=False,
        ):
            if (
                isinstance(sid, bool)
                or int(sid) != sid
            ):
                raise ValueError(
                    f"{job['id']}: invalid series ID {sid}"
                )

            sid = int(sid)

            if (
                sid not in range(
                    1, job["quota"] + 1
                )
                or sid in seen
            ):
                raise ValueError(
                    f"{job['id']}: duplicate or "
                    f"unexpected series ID {sid}"
                )

            seen.add(sid)

            observed = inspect_series(
                series,
                job,
                sid,
            )

            result["n_series"] += 1

            for key, series_counter, event_counter in (
                (
                    "shapes",
                    "shape_series",
                    "shape_events",
                ),
                (
                    "changes",
                    "trend_series",
                    "trend_events",
                ),
            ):
                items = observed[key]

                if items:
                    result[series_counter].update(
                        set(items)
                    )

                    result[event_counter].update(
                        items
                    )

    expected_ids = set(
        range(1, job["quota"] + 1)
    )

    if seen != expected_ids:
        raise ValueError(
            f"{job['id']}: expected {job['quota']} "
            f"series, found {len(seen)}"
        )

    return result


# ============================================================
# SUMMARY PRINTING
# ============================================================

def print_subtype_report(
    name,
    series_counts,
    event_counts,
    order,
):
    if not series_counts:
        return

    print(
        f"  {name} "
        "(series containing subtype / events):"
    )

    for key in order:
        print(
            f"    {key:32s} "
            f"{series_counts[key]:5d} / "
            f"{event_counts[key]:5d}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=(*SPLITS, "all"),
    )

    parser.add_argument(
        "--require-complete",
        action="store_true",
    )

    parser.add_argument(
        "--max-jobs",
        type=int,
    )

    args = parser.parse_args()

    if (
        args.max_jobs is not None
        and args.max_jobs < 1
    ):
        parser.error(
            "--max-jobs must be positive"
        )

    selected = (
        SPLITS
        if args.split == "all"
        else (args.split,)
    )

    overall = Counter()
    errors = []

    for split in selected:

        jobs = load_jobs(split)

        if args.max_jobs is not None:
            jobs = jobs[:args.max_jobs]

        print(
            f"\n{split.upper()} — "
            f"{len(jobs)} planned jobs"
        )

        split_stats = Counter()

        by_length = defaultdict(
            lambda: {
                "shapes": Counter(),
                "shape_events": Counter(),
                "trends": Counter(),
                "trend_events": Counter(),
            }
        )

        for job in jobs:

            split_stats["planned_jobs"] += 1
            split_stats["planned_series"] += (
                job["quota"]
            )

            try:
                result = audit_job(job)

                if result is None:
                    split_stats["missing_jobs"] += 1
                    split_stats["missing_series"] += (
                        job["quota"]
                    )
                    continue

                split_stats["checked_jobs"] += 1
                split_stats["checked_series"] += (
                    result["n_series"]
                )

                length = by_length[
                    job["length"]
                ]

                length["shapes"].update(
                    result["shape_series"]
                )

                length["shape_events"].update(
                    result["shape_events"]
                )

                length["trends"].update(
                    result["trend_series"]
                )

                length["trend_events"].update(
                    result["trend_events"]
                )

            except Exception as exc:

                split_stats["failed_jobs"] += 1

                errors.append(
                    f"{split}/{job['length']}/"
                    f"{job['id']}: {exc}"
                )

        print(
            f"  Validated: "
            f"{split_stats['checked_series']} / "
            f"{split_stats['planned_series']} series; "
            f"{split_stats['checked_jobs']} / "
            f"{split_stats['planned_jobs']} jobs"
        )

        print(
            f"  Missing: "
            f"{split_stats['missing_jobs']} jobs; "
            f"Invalid: "
            f"{split_stats['failed_jobs']} jobs"
        )

        for length in LENGTH_RANGES:

            observed = by_length[length]

            if (
                not observed["shapes"]
                and not observed["trends"]
            ):
                continue

            print(
                f"  {length.upper()}"
            )

            print_subtype_report(
                "Collective anomaly",
                observed["shapes"],
                observed["shape_events"],
                SHAPES,
            )

            print_subtype_report(
                "Trend shift",
                observed["trends"],
                observed["trend_events"],
                CHANGES,
            )

        overall.update(split_stats)

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n=== OVERALL AUDIT ===")

    print(
        f"Jobs: "
        f"{overall['checked_jobs']} / "
        f"{overall['planned_jobs']} | "
        f"Series: "
        f"{overall['checked_series']} / "
        f"{overall['planned_series']} | "
        f"Missing jobs: "
        f"{overall['missing_jobs']} | "
        f"Invalid jobs: "
        f"{overall['failed_jobs']}"
    )

    if errors:

        for message in errors[:15]:
            print(
                "FAIL:", message
            )

        if len(errors) > 15:
            print(
                f"... and {len(errors) - 15} "
                "more errors"
            )

    if (
        errors
        or (
            args.require_complete
            and overall["missing_jobs"]
        )
    ):
        raise SystemExit(1)

    if overall["missing_jobs"]:
        print(
            "PARTIAL AUDIT PASSED; "
            "some planned jobs are missing."
        )
    else:
        print(
            "FULL DATASET AUDIT PASSED."
        )


if __name__ == "__main__":
    main()
