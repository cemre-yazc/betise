"""Plan controlled BeTiSe training/validation generation; does not generate series.

From repository root:
    python -m model.multi_task_model.balancing_planner --dry-run
    python -m model.multi_task_model.balancing_planner --overwrite-plans

Writes two CSV plans to model/multi_task_model/plans/.
The generation runner must support 'collective_variants'
and 'trend_variants'.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from betise.scenario_builder import enumerate_type_scenarios


MODEL_DIR = Path(__file__).resolve().parent
PLAN_DIR = MODEL_DIR / "plans"

PLAN_VERSION = "localization-series-balanced-v3"

# Number of series per length category.
SPLITS = {
    "train": 10000,
    "validation": 2000,
}

LENGTHS = ("short", "medium", "long")

SEEDS = {
    "train": 110000,
    "validation": 220000,
}

SHORT_EXCLUDED_FEATURES = {
    "collective_anomaly",
    "trend_shift",
}

SHAPES = (
    "rectangular",
    "triangular",
    "ramp",
    "decay",
    "gaussian",
)

TREND_TYPES = (
    "direction_change",
    "magnitude_change",
    "direction_and_magnitude_change",
)

# Mixed variants are used only for medium/long series.
MIXED_FRACTION = 0.05

BREAKS = {
    "mean_shift",
    "variance_shift",
    "trend_shift",
}

ANOMALIES = (
    "point_anomaly",
    "collective_anomaly",
    "contextual_anomaly",
)

VOL = {
    "arch",
    "garch",
    "egarch",
    "aparch",
}

STOCH = {
    "random_walk",
    "random_walk_drift",
    "ari",
    "ima",
    "arima",
}

SEASON = {
    "single_seasonality",
    "multiple_seasonality",
    "sarma",
    "sarima",
}

TRENDS = {
    "linear_trend",
    "quadratic_trend",
    "cubic_trend",
    "exponential_trend",
    "damped_trend",
}

# Standalone stationary-positive bases.
STATIONARY = {
    "ar",
    "ma",
    "arma",
    "white_noise",
    "arfima",
}

# Eleven classification outputs.
LABELS = (
    "stationary",
    "volatility",
    "stochastic_trend",
    "deterministic_trend",
    "seasonality",
    "point_anomaly",
    "collective_anomaly",
    "contextual_anomaly",
    "mean_shift",
    "variance_shift",
    "trend_shift",
)

# ============================================================
# LOCALIZATION BALANCE: EXACT SERIES COUNTS, NOT TIMESTEPS
# ============================================================

# Equal overall (train / validation independently) numbers of series for:
# the six detection targets and the ONE combined group of series with
# no anomaly or structural-break feature.  Multi-label series contribute
# once to EACH detection target they contain.
#
# 20% of each split is an explicit, configurable quota per group:
# train:  30,000 * 0.20 = 6,000 series in each of the seven groups;
# val:     6,000 * 0.20 = 1,200 series in each group.
# These seven groups overlap, so their counts do NOT sum to split size.
#
# Short sequences do not support collective_anomaly / trend_shift,
# so those target counts are allocated equally to medium and long.
# The other detection labels redistribute their quotas to retain exact
# overall equality while preserving short-sequence coverage.

LOCALIZATION_LABELS = (
    "point_anomaly",
    "collective_anomaly",
    "contextual_anomaly",
    "mean_shift",
    "variance_shift",
    "trend_shift",
)

PER_GROUP_FRACTION = 0.20

DETECTION_TARGETS = {
    "short": {
        "point_anomaly": 0.25,
        "collective_anomaly": 0.00,
        "contextual_anomaly": 0.25,
        "mean_shift": 0.20,
        "variance_shift": 0.20,
        "trend_shift": 0.00,
    },
    "medium": {
        "point_anomaly": 0.175,
        "collective_anomaly": 0.30,
        "contextual_anomaly": 0.175,
        "mean_shift": 0.20,
        "variance_shift": 0.20,
        "trend_shift": 0.30,
    },
    "long": {
        "point_anomaly": 0.175,
        "collective_anomaly": 0.30,
        "contextual_anomaly": 0.175,
        "mean_shift": 0.20,
        "variance_shift": 0.20,
        "trend_shift": 0.30,
    },
}

# All series without ANY of the six localization features, combined.
# This is a disjoint complement of the union of localization features.
NO_LOCALIZATION_TARGETS = {length: 0.20 for length in LENGTHS}

STATIONARY_TARGET = 0.15

# ============================================================
# BACKGROUND TARGETS
# ============================================================

# These are SOFT targets.
#
# Increasing anomaly and break coverage requires more overlay
# components, especially with a maximum combination size of four.
#
# Trend shift requires linear_trend, so medium/long deterministic
# trend coverage must be at least 45%.
#
# Background targets may be relaxed by the optimizer to satisfy
# the exact detection and structural-break quotas.

BACKGROUND_TARGETS = {
    "short": {
        "volatility": 0.40,
        "stochastic_trend": 0.35,
        "deterministic_trend": 0.40,
        "seasonality": 0.40,
    },
    "medium": {
        "volatility": 0.30,
        "stochastic_trend": 0.25,
        "deterministic_trend": 0.50,
        "seasonality": 0.30,
    },
    "long": {
        "volatility": 0.30,
        "stochastic_trend": 0.25,
        "deterministic_trend": 0.50,
        "seasonality": 0.30,
    },
}

# ============================================================
# COMBINATION COMPLEXITY TARGETS
# ============================================================

# SOFT targets, not exact quotas.
#
# Medium and long require many four-component scenarios to
# accommodate the high anomaly and structural-break coverage.

COMPLEXITY_TARGETS = {
    "short": {
        1: 0.20,
        2: 0.18,
        3: 0.27,
        4: 0.35,
    },
    "medium": {
        1: 0.15,
        2: 0.02,
        3: 0.08,
        4: 0.75,
    },
    "long": {
        1: 0.15,
        2: 0.02,
        3: 0.08,
        4: 0.75,
    },
}

assert all(
    abs(sum(targets.values()) - 1) < 1e-10
    for targets in COMPLEXITY_TARGETS.values()
)

# Keep short/medium/long distributions flexible, but enforce the
# seven equal groups exactly over each complete train/validation split.
for label in LOCALIZATION_LABELS:
    overall = sum(DETECTION_TARGETS[length][label] for length in LENGTHS) / len(LENGTHS)
    assert abs(overall - PER_GROUP_FRACTION) < 1e-10, (label, overall)

assert abs(
    sum(NO_LOCALIZATION_TARGETS.values()) / len(LENGTHS)
    - PER_GROUP_FRACTION
) < 1e-10

# ============================================================
# BUILD CANONICAL SCENARIO TABLE
# ============================================================

def scenario_table(length):
    records = []

    scenarios = enumerate_type_scenarios(
        min_size=1,
        max_size=4,
        length_category=length,
    )

    for scenario in scenarios:
        bases = set(scenario["base_components"])
        features = set(scenario["feature_components"])

        if (
            length == "short"
            and features & SHORT_EXCLUDED_FEATURES
        ):
            continue

        stationary_positive = int(
            scenario["combination_size"] == 1
            and not features
            and len(bases) == 1
            and bool(bases & STATIONARY)
        )

        records.append({
            "scenario_id": scenario["scenario_id"],
            "base_components": scenario["base_components"],
            "feature_components": scenario["feature_components"],
            "combination_size": scenario["combination_size"],

            "has_break": int(bool(features & BREAKS)),
            "no_localization": int(not bool(features & set(LOCALIZATION_LABELS))),

            "stationary": stationary_positive,
            "volatility": int(bool(bases & VOL)),
            "stochastic_trend": int(bool(bases & STOCH)),
            "deterministic_trend": int(bool(features & TRENDS)),
            "seasonality": int(bool(bases & SEASON)),

            **{
                name: int(name in features)
                for name in ANOMALIES
            },

            **{
                name: int(name in features)
                for name in BREAKS
            },

            "guaranteed_stationary": stationary_positive,
        })

    if not records:
        raise ValueError(
            f"No valid scenarios for {length}"
        )

    return pd.DataFrame(records)


# ============================================================
# SOLVE SCENARIO QUOTAS
# ============================================================

def solve_scenario_quotas(split, length):

    N = SPLITS[split]

    seed = (
        SEEDS[split]
        + 10000 * LENGTHS.index(length)
    )

    df = scenario_table(length)
    n = len(df)

    # Limit concentration within individual scenarios.
    #
    # Regular scenarios: at most 1% of the length group.
    # Stationary-positive scenarios: at most 4%.

    regular_cap = max(1, N // 100)
    stationary_cap = max(
        1,
        int(np.ceil(N * 0.04))
    )

    caps = np.where(
        df["guaranteed_stationary"].to_numpy() == 1,
        stationary_cap,
        regular_cap,
    ).astype(float)

    hard = []
    soft = []

    def require(values, minimum, maximum):
        hard.append((
            np.asarray(values, dtype=float),
            minimum,
            maximum,
        ))

    def prefer(values, target, weight):
        soft.append((
            np.asarray(values, dtype=float),
            target,
            weight,
        ))

    def conditional(label, break_status):
        return (
            (df[label] == 1)
            & (df["has_break"] == break_status)
        ).to_numpy(float)

    # --------------------------------------------------------
    # HARD CONSTRAINT 0: EXACT TOTAL SERIES COUNT
    # --------------------------------------------------------

    require(np.ones(n, dtype=float),N,N,)
    
    # --------------------------------------------------------
    # HARD CONSTRAINT 1: STATIONARY BALANCE
    # --------------------------------------------------------

    stationary_quota = int(
        round(N * STATIONARY_TARGET)
    )

    require(
        df["stationary"].to_numpy(float),
        stationary_quota,
        stationary_quota,
    )

    # --------------------------------------------------------
    # HARD CONSTRAINT 2: ANOMALIES AND BREAKS
    # --------------------------------------------------------

    for label, fraction in DETECTION_TARGETS[length].items():

        quota = int(round(N * fraction))

        require(
            df[label].to_numpy(float),
            quota,
            quota,
        )

    # An all-background series belongs to ONE combined other group,
    # irrespective of how many non-localization components it contains.
    other_quota = int(round(N * NO_LOCALIZATION_TARGETS[length]))
    require(
        df["no_localization"].to_numpy(float),
        other_quota,
        other_quota,
    )

    # --------------------------------------------------------
    # HARD CONSTRAINT 3: POINT ANOMALY DIVERSITY
    # --------------------------------------------------------

    if length == "short":
        minimum = max(20, N // 15)

        require(
            conditional("point_anomaly", 0),
            minimum,
            np.inf,
        )

        require(
            conditional("point_anomaly", 1),
            minimum,
            np.inf,
        )

    # --------------------------------------------------------
    # HARD CONSTRAINT 4: ANOMALY/BREAK CO-OCCURRENCE
    # --------------------------------------------------------

    for label in ANOMALIES:
        values = conditional(label, 1)

        if values.any():
            require(
                values,
                max(10, N // 30),
                np.inf,
            )

    # --------------------------------------------------------
    # SOFT TARGETS: BACKGROUND FEATURES
    # --------------------------------------------------------

    for label, fraction in BACKGROUND_TARGETS[length].items():

        prefer(
            df[label].to_numpy(float),
            N * fraction,
            2.0,
        )

    # --------------------------------------------------------
    # SOFT TARGETS: COMBINATION SIZE
    # --------------------------------------------------------

    for size, fraction in COMPLEXITY_TARGETS[length].items():

        values = (
            df["combination_size"] == size
        ).to_numpy(float)

        prefer(
            values,
            N * fraction,
            0.5,
        )

    # --------------------------------------------------------
    # SOFT TARGET: BREAK-PRESENCE DISTRIBUTION
    # --------------------------------------------------------

    break_fraction = (
        0.40 if length == "short" else 0.72
    )

    prefer(
        df["has_break"].to_numpy(float),
        N * break_fraction,
        0.25,
    )

    # --------------------------------------------------------
    # BUILD MIXED-INTEGER LINEAR PROGRAM
    # --------------------------------------------------------

    k = len(soft)
    width = n + 2 * k

    A = np.zeros(
        (len(hard) + k, width)
    )

    lb = np.zeros(len(hard) + k)
    ub = np.zeros(len(hard) + k)

    for i, (values, lo, hi) in enumerate(hard):
        A[i, :n] = values
        lb[i] = lo
        ub[i] = hi

    for j, (values, goal, _) in enumerate(soft):
        i = len(hard) + j

        A[i, :n] = values
        A[i, n + j] = -1
        A[i, n + k + j] = 1

        lb[i] = goal
        ub[i] = goal

    rng = np.random.default_rng(seed)

    objective = np.r_[
        rng.uniform(0, 0.0001, n),
        [item[2] for item in soft],
        [item[2] for item in soft],
    ]

    result = milp(
        c=objective,

        integrality=np.r_[
            np.ones(n),
            np.zeros(2 * k),
        ],

        bounds=Bounds(
            np.zeros(width),
            np.r_[
                caps,
                np.full(2 * k, np.inf),
            ],
        ),

        constraints=LinearConstraint(
            A, lb, ub
        ),

        options={
            "time_limit": 120,
            "mip_rel_gap": 0.02,
        },
    )

    if result.x is None:
        raise RuntimeError(
            f"No feasible scenario plan for {split}/{length}: "
            f"{result.message}. Do not overwrite existing plans."
        )

    counts = np.rint(
        result.x[:n]
    ).astype(int)

    if (
        counts.sum() != N
        or (counts < 0).any()
        or (counts > caps).any()
    ):
        raise RuntimeError(
            f"Invalid allocated series for {split}/{length}"
        )

    # Verify every hard constraint.
    for values, lo, hi in hard:
        score = values @ counts

        if not (
            lo - 1e-6 <= score <= hi + 1e-6
        ):
            raise RuntimeError(
                f"Unsatisfied hard constraint for {split}/{length}: "
                f"observed {score}, required [{lo}, {hi}]"
            )

    # --------------------------------------------------------
    # BUILD PLAN
    # --------------------------------------------------------

    plan = (
        df.loc[counts > 0]
        .copy()
        .reset_index(drop=True)
    )

    plan["quota"] = counts[counts > 0]
    plan["split"] = split
    plan["length_category"] = length

    plan["generation_seed"] = [
        seed + i + 1
        for i in range(len(plan))
    ]

    # Versioned job IDs prevent mixing these new plans
    # with previously generated datasets.
    plan["job_id"] = [
        hashlib.sha256(
            f"{PLAN_VERSION}|{split}|{length}|{sid}".encode()
        ).hexdigest()[:16]
        for sid in plan["scenario_id"]
    ]

    plan["output_relpath"] = [
        f"{split}/{length}/{job_id}"
        for job_id in plan["job_id"]
    ]

    return plan


# ============================================================
# ASSIGN CATEGORICAL FEATURE VARIANTS
# ============================================================

def assign_variants(plan, split, length):
    """Balance per-series subtype assignments."""

    rng = np.random.default_rng(
        SEEDS[split]
        + 10000 * LENGTHS.index(length)
        + 987
    )

    for field in (
        "collective_variants",
        "trend_variants",
    ):
        plan[field] = pd.Series(
            [[] for _ in range(len(plan))],
            dtype=object,
        )

    for feature, field, options in (
        (
            "collective_anomaly",
            "collective_variants",
            SHAPES,
        ),
        (
            "trend_shift",
            "trend_variants",
            TREND_TYPES,
        ),
    ):

        slots = [
            (idx, j)
            for idx, row in plan.iterrows()
            if int(row[feature]) == 1
            for j in range(int(row["quota"]))
        ]

        if not slots:
            continue

        n_mixed = (
            int(round(
                MIXED_FRACTION * len(slots)
            ))
            if length != "short"
            else 0
        )

        variants = ["mixed"] * n_mixed

        remaining = len(slots) - n_mixed

        variants += [
            options[j % len(options)]
            for j in range(remaining)
        ]

        rng.shuffle(variants)

        assignments = {
            idx: [None] * int(plan.at[idx, "quota"])
            for idx, _ in slots
        }

        for (idx, j), variant in zip(
            slots, variants
        ):
            assignments[idx][j] = variant

        for idx, values in assignments.items():
            plan.at[idx, field] = values

        counts = pd.Series(
            variants
        ).value_counts()

        print(
            f"  {feature} variants: "
            + ", ".join(
                f"{name}={int(counts.get(name, 0))}"
                for name in (*options, "mixed")
            )
        )

    return plan


# ============================================================
# PREPARE ONE LENGTH-CATEGORY PLAN
# ============================================================

def make_plan(split, length):

    plan = assign_variants(
        solve_scenario_quotas(split, length),
        split,
        length,
    )

    N = SPLITS[split]

    print(
        f"{split:10s} {length:6s}: "
        f"{N} series | {len(plan)} scenario jobs"
    )

    rates = (
        plan[list((*LABELS, "no_localization"))]
        .multiply(plan["quota"], axis=0)
        .sum() / N
    )

    print(
        "  Label rates: "
        + ", ".join(
            f"{key}={value:.1%}"
            for key, value in rates.items()
        )
    )

    for field in (
        "base_components",
        "feature_components",
        "collective_variants",
        "trend_variants",
    ):
        plan[field] = plan[field].map(json.dumps)

    return plan


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite-plans",
        action="store_true",
    )

    args = parser.parse_args()

    destinations = {
        split: (
            PLAN_DIR / f"{split}_generation_plan.csv"
        )
        for split in SPLITS
    }

    existing = [
        path
        for path in destinations.values()
        if path.exists()
    ]

    if existing and not (
        args.dry_run
        or args.overwrite_plans
    ):
        raise FileExistsError(
            f"Plan(s) already exist: {existing}"
        )

    plans = {}

    for split in SPLITS:

        plan = pd.concat(
            [
                make_plan(split, length)
                for length in LENGTHS
            ],
            ignore_index=True,
        )

        assert (
            int(plan["quota"].sum())
            == 3 * SPLITS[split]
        )

        assert (
            plan["job_id"].is_unique
            and plan["generation_seed"].is_unique
        )

        # HARD postcondition, across ALL three length categories:
        # every localization feature and the combined background group
        # must appear in exactly the same number of series.
        expected = int(round(3 * SPLITS[split] * PER_GROUP_FRACTION))
        counts = {
            label: int((plan[label] * plan["quota"]).sum())
            for label in (*LOCALIZATION_LABELS, "no_localization")
        }
        if any(count != expected for count in counts.values()):
            raise RuntimeError(
                f"Localization balance failed for {split}: "
                f"expected {expected} each, observed {counts}. "
                "Existing plan files have NOT been overwritten."
            )
        print(f"  {split} EXACT localization series balance: {counts}")
        plans[split] = plan

    if args.dry_run:
        print(
            "DRY RUN PASSED — "
            "no files saved, no series generated."
        )
        return

    PLAN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    columns = [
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
        "has_break",
        "no_localization",
        "guaranteed_stationary",
        *LABELS,
    ]

    for split, plan in plans.items():

        plan[columns].to_csv(
            destinations[split],
            index=False,
        )

        print(
            f"SAVED: {destinations[split]} "
            f"| {int(plan['quota'].sum())} series"
        )

    print(
        "Two CSV plans created. "
        "No datasets generated."
    )


if __name__ == "__main__":
    main()
