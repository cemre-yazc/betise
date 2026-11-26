
"""Generate BeTiSe datasets with controlled categorical subtypes.

From repository root:

    python -m model.generation_runner --split train --dry-run
    python -m model.generation_runner --split validation --dry-run

    python -m model.generation_runner --split train --max-jobs 1
    python -m model.generation_runner --split train --skip-existing

    python -m model.generation_runner --split validation --skip-existing

Requires the plans created by model.balancing_planner.
"""

import argparse
import json
import random
import shutil
from pathlib import Path
import copy

import numpy as np
import pandas as pd

from betise.config import load_params_config
from betise.full_dataset_generation import generate_full_series

from betise.scenario_builder import (
    build_feature_variants,
    build_type_scenario,
    get_scenario_feature_variants,
    to_generation_composition,
)

from betise.scenario_output import (
    _attach_scenario_context,
    _write_shard,
)


MODEL_DIR = Path(__file__).resolve().parent
PLAN_DIR = MODEL_DIR / "plans"
DATA_DIR = MODEL_DIR / "datasets"

SPLITS = ("train", "validation")

LENGTH_RANGES = {
    "short": (50, 100),
    "medium": (200, 500),
    "long": (1000, 5000),
}

# Experimental strength ranges for structural breaks.
# These apply only to this dataset generation runner.

SHIFT_SCALE_RANGES = {
    "variance_shift": {
        "short": (1.0, 2.0),
        "medium": (1.0, 2.0),
        "long": (1.0, 2.0),
    },
    "trend_shift": {
        "short": (3.0, 4.0),
        "medium": (1.0, 2.0),
        "long": (1.0, 1.0),
    },
}

SHAPES = (
    "rectangular",
    "triangular",
    "ramp",
    "decay",
    "gaussian",
)

CHANGES = (
    "direction_change",
    "magnitude_change",
    "direction_and_magnitude_change",
)

RUNNER_VERSION = "controlled-subtypes-length-scaled-v2"

# ============================================================
# LOAD AND VALIDATE GENERATION PLAN
# ============================================================

def parse_list(value, field, job_id):
    try:
        result = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid JSON in {field}, job {job_id}"
        ) from exc

    if not isinstance(result, list):
        raise ValueError(
            f"{field} must be a JSON list: {job_id}"
        )

    return result


def load_jobs(split):
    path = PLAN_DIR / f"{split}_generation_plan.csv"

    if not path.is_file():
        raise FileNotFoundError(
            f"Generate the CSV plan first: {path}"
        )

    df = pd.read_csv(path)

    required = {
        "job_id",
        "split",
        "length_category",
        "combination_size",
        "scenario_id",
        "base_components",
        "feature_components",
        "quota",
        "generation_seed",
        "output_relpath",
        "collective_variants",
        "trend_variants",
    }

    missing = required - set(df.columns)

    if df.empty or missing:
        raise ValueError(
            f"Empty plan or missing columns: {sorted(missing)}"
        )

    if (
        not df.job_id.is_unique
        or not df.generation_seed.is_unique
    ):
        raise ValueError(
            "Duplicate job IDs or generation seeds"
        )

    if (
        (df.split != split).any()
        or not df.length_category.isin(LENGTH_RANGES).all()
    ):
        raise ValueError(
            "Invalid split or length category"
        )

    jobs = []

    for row in df.itertuples(index=False):
        job_id = str(row.job_id)
        quota = int(row.quota)
        seed = int(row.generation_seed)

        if (
            quota <= 0
            or quota != row.quota
            or seed != row.generation_seed
        ):
            raise ValueError(
                f"Invalid quota/seed in job {job_id}"
            )

        bases = parse_list(
            row.base_components,
            "base_components",
            job_id,
        )

        features = parse_list(
            row.feature_components,
            "feature_components",
            job_id,
        )

        collective = parse_list(
            row.collective_variants,
            "collective_variants",
            job_id,
        )

        trend = parse_list(
            row.trend_variants,
            "trend_variants",
            job_id,
        )

        if not all(
            isinstance(x, str)
            for x in bases + features
        ):
            raise ValueError(
                f"Invalid component names in job {job_id}"
            )

        scenario = build_type_scenario(
            base_components=bases,
            feature_components=features,
            length_category=row.length_category,
        )

        if (
            scenario["scenario_id"] != row.scenario_id
            or scenario["combination_size"]
            != int(row.combination_size)
        ):
            raise ValueError(
                f"Scenario mismatch in job {job_id}"
            )

        expected_path = (
            f"{split}/{row.length_category}/{job_id}"
        )

        if (
            str(row.output_relpath).replace("\\", "/")
            != expected_path
        ):
            raise ValueError(
                f"Unexpected output path in job {job_id}"
            )

        # Validate per-series subtype assignments.
        for feature, planned, choices in (
            (
                "collective_anomaly",
                collective,
                SHAPES,
            ),
            (
                "trend_shift",
                trend,
                CHANGES,
            ),
        ):
            if feature in features:
                if (
                    len(planned) != quota
                    or any(
                        x not in (*choices, "mixed")
                        for x in planned
                    )
                ):
                    raise ValueError(
                        f"Invalid {feature} assignments "
                        f"in job {job_id}"
                    )

                if (
                    row.length_category == "short"
                    and "mixed" in planned
                ):
                    raise ValueError(
                        f"Mixed subtype not allowed "
                        f"for short job {job_id}"
                    )

            elif planned:
                raise ValueError(
                    f"Unexpected {feature} assignments "
                    f"in job {job_id}"
                )

        jobs.append({
            "id": job_id,
            "split": split,
            "length": row.length_category,
            "scenario": scenario,
            "bases": bases,
            "features": features,
            "quota": quota,
            "seed": seed,
            "collective": collective,
            "trend": trend,
            "output": (
                DATA_DIR
                / split
                / row.length_category
                / job_id
            ),
        })

    totals = {
        length: sum(
            job["quota"]
            for job in jobs
            if job["length"] == length
        )
        for length in LENGTH_RANGES
    }

    if (
        min(totals.values()) <= 0
        or len(set(totals.values())) != 1
    ):
        raise ValueError(
            f"Unequal per-length quotas: {totals}"
        )

    return jobs


# ============================================================
# SELECT VALID CATEGORICAL RECIPES
# ============================================================

def allowed_variants(job, catalogue):
    """Apply existing BeTiSe scenario and length rules."""

    by_feature = {}

    for feature in job["features"]:
        variants = get_scenario_feature_variants(
            feature_name=feature,
            variants=catalogue[feature],
            active_features=job["features"],
            length_category=job["length"],
        )

        if not variants:
            raise ValueError(
                f"No valid recipes for {feature} "
                f"in job {job['id']}"
            )

        by_feature[feature] = variants

    # Ensure every assigned subtype has a legal recipe.
    for feature, assignments, strategy_field in (
        (
            "collective_anomaly",
            job["collective"],
            "shape_strategy",
        ),
        (
            "trend_shift",
            job["trend"],
            "change_type",
        ),
    ):
        if feature not in job["features"]:
            continue

        options = by_feature[feature]

        for assignment in set(assignments):
            candidates = [
                variant
                for variant in options
                if (
                    variant["params"].get(strategy_field)
                    == assignment
                )
                and (
                    assignment != "mixed"
                    or (
                        variant["params"].get("mode")
                        == "multiple"
                        and int(
                            variant["params"].get(
                                "num_anomalies"
                                if feature == "collective_anomaly"
                                else "num_breaks",
                                0,
                            )
                        ) >= 2
                    )
                )
            ]

            if not candidates:
                raise ValueError(
                    f"No legal {feature} recipe for "
                    f"{assignment!r}, job {job['id']}"
                )

    return by_feature


def choose_recipe(job, per_feature, position, rng):
    """Select a valid recipe and apply planned subtypes."""

    variant_ids = {}
    overrides = {}

    for feature in job["features"]:
        options = per_feature[feature]
        assigned = None
        strategy_field = None

        if feature == "collective_anomaly":
            assigned = job["collective"][position]
            strategy_field = "shape_strategy"

        elif feature == "trend_shift":
            assigned = job["trend"][position]
            strategy_field = "change_type"

        if assigned is not None:
            options = [
                variant
                for variant in options
                if (
                    variant["params"].get(strategy_field)
                    == assigned
                )
            ]

        chosen = rng.choice(options)

        variant_ids[feature] = chosen["variant_id"]
        overrides[feature] = dict(chosen["params"])

    materialized = dict(job["scenario"])

    materialized["feature_overrides"] = overrides
    materialized["categorical_variant_ids"] = variant_ids

    if variant_ids:
        suffix = "__".join(
            variant_ids[feature]
            for feature in job["features"]
        )

        materialized["materialized_scenario_id"] = (
            job["scenario"]["scenario_id"]
            + "__"
            + suffix
        )
    else:
        materialized["materialized_scenario_id"] = (
            job["scenario"]["scenario_id"]
        )

    composition = to_generation_composition(
        materialized
    )

    # --------------------------------------------------------
    # Force collective-anomaly shape
    # --------------------------------------------------------

    if "collective_anomaly" in job["features"]:
        selected = job["collective"][position]

        cfg = composition[
            "feature_overrides"
        ]["collective_anomaly"]

        if selected == "mixed":
            count = int(cfg["num_anomalies"])

            if count < 2 or count > len(SHAPES):
                raise ValueError(
                    "Mixed collective anomaly needs "
                    "2-5 intervals"
                )

            # Distinct shapes are guaranteed.
            cfg["anomaly_shapes"] = rng.sample(
                SHAPES, count
            )

        else:
            cfg["anomaly_shapes"] = [selected]

    # --------------------------------------------------------
    # Force trend-shift change type
    # --------------------------------------------------------

    if "trend_shift" in job["features"]:
        selected = job["trend"][position]

        cfg = composition[
            "feature_overrides"
        ]["trend_shift"]

        if selected == "mixed":
            count = int(cfg["num_breaks"])

            if count < 2 or count > len(CHANGES):
                raise ValueError(
                    "Mixed trend shift needs 2-3 changes"
                )

            # Important:
            # The generator randomly samples changes when
            # change_type="mixed".
            #
            # Instead, supply the exact per-break list.
            cfg["change_type"] = "direction_change"

            cfg["change_types"] = rng.sample(
                CHANGES, count
            )

        else:
            cfg["change_type"] = selected

            cfg["change_types"] = [
                selected
            ] * int(cfg.get("num_breaks", 1))

    return materialized, composition


# ============================================================
# VERIFY GENERATED METADATA
# ============================================================

def metadata_subtypes(frame, column, feature):
    if column not in frame.columns:
        raise ValueError(
            f"Missing metadata column {column}"
        )

    raw = frame[column].iloc[0]

    value = (
        json.loads(raw)
        if isinstance(raw, str)
        else raw
    )

    if (
        not isinstance(value, dict)
        or not isinstance(value.get(feature), list)
    ):
        raise ValueError(
            f"Unexpected {column} metadata: {value!r}"
        )

    return value[feature]


def check_generated(frame, job, position):
    """Verify planned variants against actual output."""

    specifications = (
        (
            "collective_anomaly",
            job["collective"],
            "anomaly_shapes",
            SHAPES,
        ),
        (
            "trend_shift",
            job["trend"],
            "trend_shift_change_types",
            CHANGES,
        ),
    )

    for feature, assignments, column, known in specifications:
        if feature not in job["features"]:
            continue

        actual = metadata_subtypes(
            frame, column, feature
        )

        expected = assignments[position]

        if (
            not actual
            or any(x not in known for x in actual)
        ):
            raise ValueError(
                f"Invalid generated {feature} types: "
                f"{actual}"
            )

        if expected == "mixed":
            valid = (
                len(actual) >= 2
                and len(set(actual)) >= 2
            )
        else:
            valid = set(actual) == {expected}

        if not valid:
            raise ValueError(
                f"Job {job['id']}, series {position + 1}: "
                f"planned {feature}={expected}, "
                f"generated {actual}"
            )


# ============================================================
# GENERATE ONE JOB
# ============================================================

def prepare_series_parameters(
    params_cfg,
    composition,
    length_category,
    rng,
):
    """
    Apply experimental scale factors for one series.

    The shared params.json and generator defaults are
    never modified.

    Selected values are also recorded in feature_overrides
    for reproducibility and later auditing.
    """

    selected_scales = {}

    for feature, ranges in SHIFT_SCALE_RANGES.items():

        if feature not in composition["features"]:
            continue

        low, high = ranges[length_category]

        if low == high:
            scale_factor = float(low)
        else:
            scale_factor = float(rng.uniform(low, high))

        selected_scales[feature] = scale_factor

    if not selected_scales:
        return params_cfg

    # Create a separate numerical configuration
    # without changing the shared defaults.
    series_params = copy.deepcopy(params_cfg)

    break_params = series_params.setdefault(
        "structural_breaks", {}
    )

    feature_overrides = composition.setdefault(
        "feature_overrides", {}
    )

    for feature, scale_factor in selected_scales.items():

        # This is the configuration actually read
        # by dataset_generation.apply_feature().
        break_params.setdefault(
            feature, {}
        )["scale_factor"] = scale_factor

        # Record the selected strength alongside
        # the series' categorical configuration.
        feature_overrides.setdefault(
            feature, {}
        )["scale_factor"] = scale_factor

    return series_params

def generate_job(job, variants, params_cfg):
    output = job["output"]

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    temporary = output.with_name(
        output.name + ".partial"
    )

    if temporary.exists():
        raise FileExistsError(
            f"Remove incomplete temporary folder "
            f"before retrying: {temporary}"
        )

    # Independent and reproducible job seeds.
    random.seed(job["seed"])
    np.random.seed(job["seed"])

    rng = random.Random(job["seed"] + 701)

    # Independent random stream for numerical scaling.
    scale_rng = random.Random(job["seed"] + 1703)

    temporary.mkdir(parents=True)

    buffers = []
    shard = 0
    completed = 0

    try:
        for i in range(job["quota"]):
            materialized, composition = choose_recipe(
                job,
                variants,
                i,
                rng,
            )

            length = rng.randint(
                *LENGTH_RANGES[job["length"]]
            )

            series_params = prepare_series_parameters(
                params_cfg=params_cfg,
                composition=composition,
                length_category=job["length"],
                rng=scale_rng,
            )

            # Limited retries for stochastic generation
            # failures, without changing the planned subtype.
            for attempt in range(3):
                try:
                    frame = generate_full_series(
                        composition=composition,
                        full_cfg={
                            "feature_defaults": {}
                        },
                        params_cfg=series_params,
                        series_id=i + 1,
                        length=length,
                    )

                    check_generated(
                        frame, job, i
                    )
                    break

                except (ValueError, RuntimeError) as exc:
                    if attempt == 2:
                        raise RuntimeError(
                            "Generation failed after "
                            "3 attempts: "
                            f"job={job['id']}, "
                            f"series={i + 1}"
                        ) from exc

            context = {
                "type_scenario_id": (
                    job["scenario"]["scenario_id"]
                ),
                "materialized_scenario_id": (
                    materialized[
                        "materialized_scenario_id"
                    ]
                ),
                "combination_size": (
                    job["scenario"]["combination_size"]
                ),
                "recipe_index": i + 1,
                "realization_index": 1,
                "seed": job["seed"],
                "categorical_variant_ids": (
                    materialized[
                        "categorical_variant_ids"
                    ]
                ),
                "feature_overrides": (
                    composition["feature_overrides"]
                ),
            }

            buffers.append(
                _attach_scenario_context(
                    frame,
                    context,
                )
            )

            completed += 1

            # Keep each series complete inside a shard.
            if (
                len(buffers) == 25
                or i + 1 == job["quota"]
            ):
                _write_shard(
                    frames=buffers,
                    output_dir=temporary,
                    combination_size=(
                        job["scenario"][
                            "combination_size"
                        ]
                    ),
                    shard_index=shard,
                )

                buffers = []
                shard += 1

        summary = {
            "runner_version": RUNNER_VERSION,
            "total_series": completed,
            "seed": job["seed"],
            "base_components": job["bases"],
            "feature_components": job["features"],
            "length_category": job["length"],
            "collective_variants": job["collective"],
            "trend_variants": job["trend"],
            "shard_count": shard,
        }

        (
            temporary / "request_summary.json"
        ).write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        # Only mark the final job complete after
        # successful generation and verification.
        temporary.rename(output)

    except Exception:
        shutil.rmtree(
            temporary,
            ignore_errors=True,
        )
        raise


# ============================================================
# SKIP VERIFIED EXISTING JOBS
# ============================================================

def matches_existing(job):
    path = job["output"]

    summary_path = (
        path / "request_summary.json"
    )

    if not summary_path.is_file():
        return False

    try:
        saved = json.loads(
            summary_path.read_text(
                encoding="utf-8"
            )
        )

        expected = {
            "runner_version": RUNNER_VERSION,
            "total_series": job["quota"],
            "seed": job["seed"],
            "base_components": job["bases"],
            "feature_components": job["features"],
            "length_category": job["length"],
            "collective_variants": job["collective"],
            "trend_variants": job["trend"],
        }

        if any(
            saved.get(key) != value
            for key, value in expected.items()
        ):
            return False

        files = sorted(
            path.rglob("part-*.parquet")
        )

        if len(files) != saved.get("shard_count"):
            return False

        ids = set()

        for file in files:
            values = pd.read_parquet(
                file,
                columns=["series_id"],
            )["series_id"].unique()

            if ids.intersection(values):
                return False

            ids.update(
                int(value)
                for value in values
            )

        return ids == set(
            range(1, job["quota"] + 1)
        )

    except (OSError, ValueError, KeyError):
        return False


# ============================================================
# COMMAND LINE
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=SPLITS,
    )

    parser.add_argument(
        "--job-id",
        help="Generate only one specific planned job",
    )

    parser.add_argument(
        "--max-jobs",
        type=int,
    )

    parser.add_argument(
        "--feature",
        help="Only jobs containing this overlay feature",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--skip-existing",
        action="store_true",
    )

    args = parser.parse_args()

    if (
        args.max_jobs is not None
        and args.max_jobs < 1
    ):
        parser.error(
            "--max-jobs must be positive"
        )

    jobs = load_jobs(args.split)

    if args.job_id:
        jobs = [
            job
            for job in jobs
            if job["id"] == args.job_id
        ]

        if not jobs:
            parser.error(
                f"Job {args.job_id!r} not found"
            )

    if args.feature:
        jobs = [
            job
            for job in jobs
            if args.feature in job["features"]
        ]

        if not jobs:
            parser.error(
                f"No jobs contain {args.feature!r}"
            )

    if args.max_jobs:
        jobs = jobs[:args.max_jobs]

    # Validate all selected jobs before writing data.
    catalogue = build_feature_variants()

    prepared = [
        (
            job,
            allowed_variants(job, catalogue),
        )
        for job in jobs
    ]

    total = sum(
        job["quota"]
        for job, _ in prepared
    )

    print(
        f"Split={args.split} "
        f"jobs={len(prepared)} "
        f"series={total}"
    )

    if args.dry_run:
        for job, _ in prepared[:5]:
            print(
                f"  {job['length']}: "
                f"{job['bases']} + "
                f"{job['features']} "
                f"x{job['quota']}"
            )

        print(
            "DRY RUN PASSED — "
            "no files generated."
        )
        return

    params_cfg = load_params_config()

    for i, (job, variants) in enumerate(
        prepared, 1
    ):
        output = job["output"]

        if output.exists():
            if (
                args.skip_existing
                and matches_existing(job)
            ):
                print(
                    f"[{i}/{len(prepared)}] "
                    f"SKIP {job['id']}",
                    flush=True,
                )
                continue

            raise FileExistsError(
                "Existing output is not verified: "
                f"{output}"
            )

        print(
            f"[{i}/{len(prepared)}] "
            f"GENERATE {job['length']} "
            f"{job['id']} "
            f"x{job['quota']}",
            flush=True,
        )

        generate_job(
            job,
            variants,
            params_cfg,
        )

    print(
        "Generation completed. "
        "Check dataset audit before training."
    )


if __name__ == "__main__":
    main()
