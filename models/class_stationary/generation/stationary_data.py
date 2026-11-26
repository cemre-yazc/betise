"""BeTiSe stationary-expert data planning, generation, and auditing.

Place at: <repo>/models/class_stationary/generation/stationary_data.py
Run from the BeTiSe repository root, inside your usual Python environment:

    python -m models.class_stationary.generation.stationary_data plan --train-per-length 2000 --validation-per-length 400 --dry-run
    python -m models.class_stationary.generation.stationary_data plan --train-per-length 2000 --validation-per-length 400
    python -m models.class_stationary.generation.stationary_data generate --split train --max-jobs 2 --dry-run
    python -m models.class_stationary.generation.stationary_data generate --split train
    python -m models.class_stationary.generation.stationary_data generate --split validation
    python -m models.class_stationary.generation.stationary_data audit --split all --require-complete

Counts above are EXAMPLES, not an agreed dataset size. Neither plan nor generation
silently overwrites existing work. This expert uses BeTiSe's CURRENT is_stationary
label: standalone AR/MA/ARMA/white_noise and default standalone ARFIMA are positive;
other standalone bases and every multi-component/overlay scenario are negative.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

# Project imports are delayed, so help and standalone tests work without the repo.
HERE = Path(__file__).resolve().parent
EXPERT = HERE.parent
PLANS = HERE
DATASETS = EXPERT / "datasets"
EXPERT_NAME = "class_stationary"
LENGTHS = {"short": (50, 100), "medium": (200, 500), "long": (1000, 5000)}
SPLITS = ("train", "validation")
POSITIVE_BASES = ("ar", "ma", "arma", "white_noise", "arfima")
STATIONARY_CORE = frozenset(POSITIVE_BASES)
VOL = frozenset(("arch", "garch", "egarch", "aparch"))
STOCH = frozenset(("random_walk", "random_walk_drift", "ari", "ima", "arima"))
SEASON = frozenset(("single_seasonality", "multiple_seasonality", "sarma", "sarima"))
TRENDS = frozenset(("linear_trend", "quadratic_trend", "cubic_trend", "exponential_trend", "damped_trend"))
ANOMALIES = ("point_anomaly", "collective_anomaly", "contextual_anomaly")
BREAKS = ("mean_shift", "variance_shift", "trend_shift")
OTHER_LABELS = (
    "volatility", "stochastic_trend", "deterministic_trend", "seasonality",
    "fractional", *ANOMALIES, *BREAKS,
)
REQUIRED_PARQUET = {
    "series_id", "time", "data", "length", "base_components", "feature_components",
    "is_stationary", "combination_size", "generation_seed",
}


def _json_list(value):
    result = json.loads(value) if isinstance(value, str) else value
    if isinstance(result, np.ndarray):
        result = result.tolist()
    if not isinstance(result, list) or not all(isinstance(v, str) for v in result):
        raise ValueError(f"Invalid component list: {value!r}")
    return result


def _labels(bases, features):
    b, f = set(bases), set(features)
    return {
        "volatility": int(bool(b & VOL)),
        "stochastic_trend": int(bool(b & STOCH)),
        "deterministic_trend": int(bool(f & TRENDS)),
        "seasonality": int(bool(b & SEASON)),
        "fractional": int("arfima" in b),
        **{v: int(v in f) for v in (*ANOMALIES, *BREAKS)},
    }


def _positive(bases, features):
    # With the CURRENT default ARFIMA d_range=(0.25, 0.49), standalone ARFIMA
    # always has base_stationary=1. The post-generation audit verifies it.
    return int(len(bases) == 1 and not features and bases[0] in STATIONARY_CORE)


def _candidates(length, max_size):
    from betise.scenario_builder import enumerate_type_scenarios

    rows = []
    for s in enumerate_type_scenarios(min_size=1, max_size=max_size, length_category=length):
        bases = list(s["base_components"])
        features = list(s["feature_components"])
        rows.append({
            "scenario_id": s["scenario_id"],
            "base_components": bases,
            "feature_components": features,
            "combination_size": int(s["combination_size"]),
            "target": _positive(bases, features),
            "has_overlay": int(bool(features)),
            "has_stationary_core": int(bool(set(bases) & set(POSITIVE_BASES[:4]))),
            **_labels(bases, features),
        })
    df = pd.DataFrame(rows)
    if df.empty or df["scenario_id"].duplicated().any():
        raise RuntimeError(f"No unique valid BeTiSe scenarios for length={length}")
    return df


def _fair_positive_quotas(df, positive_count, seed):
    positive = df.loc[df["target"] == 1].copy()
    found = {r["base_components"][0] for _, r in positive.iterrows()}
    if found != set(POSITIVE_BASES) or len(positive) != len(POSITIVE_BASES):
        raise RuntimeError(f"Expected 5 standalone positive bases, found: {sorted(found)}")
    base = positive_count // 5
    rest = positive_count % 5
    # Rotate the remainder for unbiased allocations over splits and lengths.
    order = list(POSITIVE_BASES)
    start = seed % len(order)
    extras = set((order * 2)[start:start + rest])
    positive["quota"] = [base + int(b[0] in extras) for b in positive["base_components"]]
    return positive


def _solve_negative(neg, count, seed, max_size):
    """Reuse our original MILP approach: hard coverage and soft diversity goals."""
    n = len(neg)
    if n == 0:
        raise RuntimeError("No stationary-negative scenarios")
    # At least ~50 different negative scenarios when feasible. The cap may be
    # raised only if the candidate pool itself is smaller.
    cap = max(1, math.ceil(count / min(n, 50)))
    caps = np.full(n, float(cap))
    hard = []
    soft = []

    def require(mask, minimum, maximum=np.inf, name=""):
        values = np.asarray(mask, dtype=float)
        if minimum > 0 and not values.any():
            raise RuntimeError(f"Impossible coverage constraint: {name}")
        hard.append((values, float(minimum), float(maximum), name))

    def prefer(mask, target, weight):
        values = np.asarray(mask, dtype=float)
        if values.any():
            soft.append((values, float(target), float(weight)))

    require(np.ones(n), count, count, "negative count")

    # EVERY feasible secondary classification class must occur in negatives.
    # This includes the entire 11-dimensional secondary label inventory.
    for label in OTHER_LABELS:
        mask = (neg[label] == 1).to_numpy(float)
        if not mask.any():
            raise RuntimeError(f"No negative scenario contains label {label!r}; revise max-size/rules")
        require(mask, max(1, math.ceil(count * 0.02)), name=f"secondary label {label}")
        prefer(mask, count * 0.17, weight=2.0)

    # Every available base subtype and feature subtype represented at least once.
    bases_all = sorted({b for bases in neg["base_components"] for b in bases})
    features_all = sorted({f for features in neg["feature_components"] for f in features})
    for base in bases_all:
        mask = neg["base_components"].map(lambda items: base in items).to_numpy(float)
        require(mask, max(1, math.ceil(count * 0.002)), name=f"base subtype {base}")
    for feature in features_all:
        mask = neg["feature_components"].map(lambda items: feature in items).to_numpy(float)
        require(mask, max(1, math.ceil(count * 0.002)), name=f"feature subtype {feature}")

    # Include standalone negative bases, multiple-base scenarios, and overlays.
    for label, mask in {
        "no_overlay": (neg["has_overlay"] == 0).to_numpy(float),
        "with_overlay": (neg["has_overlay"] == 1).to_numpy(float),
        "core_with_overlay": ((neg["has_stationary_core"] == 1) & (neg["has_overlay"] == 1)).to_numpy(float),
        "single_negative_base": ((neg["combination_size"] == 1) & (neg["has_overlay"] == 0)).to_numpy(float),
        "multi_component": (neg["combination_size"] >= 2).to_numpy(float),
    }.items():
        if mask.any():
            require(mask, 1, name=label)
    for size in range(1, max_size + 1):
        mask = (neg["combination_size"] == size).to_numpy(float)
        if mask.any():
            require(mask, 1, name=f"combination size {size}")
            prefer(mask, count / max_size, weight=1.0)

    # Main soft target: don't make presence of overlay a shortcut for the label.
    prefer((neg["has_overlay"] == 0).to_numpy(float), count * 0.25, 1.5)
    prefer(((neg["has_stationary_core"] == 1) & (neg["has_overlay"] == 1)).to_numpy(float), count * 0.15, 1.5)

    k = len(soft)
    m = n + 2 * k
    # Sparse matrix avoids an unnecessary large dense allocation.
    from scipy.sparse import lil_matrix
    A = lil_matrix((len(hard) + k, m), dtype=float)
    lower = np.zeros(len(hard) + k)
    upper = np.zeros(len(hard) + k)
    for i, (values, lo, hi, _) in enumerate(hard):
        A[i, :n] = values
        lower[i], upper[i] = lo, hi
    for j, (values, desired, _) in enumerate(soft):
        i = len(hard) + j
        A[i, :n] = values
        A[i, n + j] = -1
        A[i, n + k + j] = 1
        lower[i] = upper[i] = desired
    rng = np.random.default_rng(seed)
    objective = np.r_[rng.uniform(0, 0.0001, n),
                      [v[2] for v in soft], [v[2] for v in soft]]
    result = milp(
        c=objective,
        integrality=np.r_[np.ones(n), np.zeros(2 * k)],
        bounds=Bounds(np.zeros(m), np.r_[caps, np.full(2 * k, np.inf)]),
        constraints=LinearConstraint(A.tocsr(), lower, upper),
        options={"time_limit": 120, "mip_rel_gap": 0.03},
    )
    if result.x is None:
        raise RuntimeError(f"Negative scenario MILP infeasible: {result.message}")
    quotas = np.rint(result.x[:n]).astype(int)
    if (quotas < 0).any() or (quotas > cap).any() or int(quotas.sum()) != count:
        raise RuntimeError("MILP returned invalid negative quotas")
    for vals, lo, hi, name in hard:
        value = float(vals @ quotas)
        if not lo - 1e-5 <= value <= hi + 1e-5:
            raise RuntimeError(f"Unmet hard constraint {name}: {value}, required [{lo},{hi}]")
    selected = neg.loc[quotas > 0].copy()
    selected["quota"] = quotas[quotas > 0]
    return selected


def _make_split_plan(split, per_length, max_size, seed):
    if per_length <= 0 or per_length % 2:
        raise ValueError("--*-per-length must be a positive even integer")
    frames = []
    for len_index, length in enumerate(LENGTHS):
        local_seed = seed + (0 if split == "train" else 10_000_000) + 1_000_000 * len_index
        df = _candidates(length, max_size)
        pos = _fair_positive_quotas(df, per_length // 2, local_seed)
        neg = _solve_negative(df.loc[df["target"] == 0].copy(), per_length // 2,
                              local_seed + 12345, max_size)
        selected = pd.concat([pos, neg], ignore_index=True)
        selected = selected.loc[selected["quota"] > 0].copy()
        selected["split"] = split
        selected["length_category"] = length
        selected["generation_seed"] = [local_seed + 1 + i for i in range(len(selected))]
        selected["job_id"] = [hashlib.sha256(
            f"{EXPERT_NAME}|{split}|{length}|{sid}|{seed}".encode("utf-8")
        ).hexdigest()[:20] for sid in selected["scenario_id"]]
        selected["output_relpath"] = [
            f"{split}/{length}/{jid}" for jid in selected["job_id"]
        ]
        selected["policy"] = "stationary_expert_v1"
        assert (selected["quota"].sum() == per_length
                and selected.loc[selected["target"] == 1, "quota"].sum() == per_length // 2
                and selected.loc[selected["target"] == 0, "quota"].sum() == per_length // 2)
        print(f"{split:10s}/{length:6s}: {per_length} planned "
              f"({per_length//2} positive, {per_length//2} negative), "
              f"{len(selected)} scenario jobs")
        present = {label: int((neg[label] * neg["quota"]).sum())
                   for label in OTHER_LABELS}
        print("  Negative coverage: " + ", ".join(f"{k}={v}" for k, v in present.items()))
        frames.append(selected)
    plan = pd.concat(frames, ignore_index=True)
    if not plan["job_id"].is_unique or not plan["generation_seed"].is_unique:
        raise RuntimeError("Duplicate jobs/seeds in plan")
    for col in ("base_components", "feature_components"):
        plan[col] = plan[col].map(json.dumps)
    return plan


def _plan_path(split):
    return PLANS / f"{split}_plan.csv"


def command_plan(args):
    plans = {}
    if not args.dry_run:
        existing = [str(_plan_path(x)) for x in SPLITS if _plan_path(x).exists()]
        if existing:
            raise FileExistsError("Refusing to overwrite plans: " + ", ".join(existing))
    for split, n in (("train", args.train_per_length),
                     ("validation", args.validation_per_length)):
        plans[split] = _make_split_plan(split, n, args.max_size, args.seed)
    if args.dry_run:
        print("DRY RUN PASSED — no plans or datasets written")
        return
    PLANS.mkdir(parents=True, exist_ok=True)
    for split, df in plans.items():
        path = _plan_path(split)
        df.to_csv(path, index=False)
        print(f"Saved {path}: {int(df['quota'].sum())} series")
    print("Planning complete; no Parquet series generated")


def _read_jobs(split):
    path = _plan_path(split)
    if not path.exists():
        raise FileNotFoundError(f"Plan does not exist: {path}")
    df = pd.read_csv(path)
    required = {"job_id", "split", "length_category", "scenario_id",
                "base_components", "feature_components", "combination_size",
                "quota", "generation_seed", "output_relpath", "target", "policy"}
    missing = required - set(df.columns)
    if df.empty or missing:
        raise ValueError(f"Empty/invalid plan {path}; missing {sorted(missing)}")
    if (df["split"] != split).any() or not df["job_id"].is_unique or not df["generation_seed"].is_unique:
        raise ValueError("Invalid split or duplicate job IDs/seeds")
    if not df["policy"].eq("stationary_expert_v1").all():
        raise ValueError("Unknown plan policy version")
    from betise.scenario_builder import build_type_scenario
    jobs = []
    for r in df.itertuples(index=False):
        if r.length_category not in LENGTHS:
            raise ValueError(f"Invalid length: {r.length_category}")
        bases, features = _json_list(r.base_components), _json_list(r.feature_components)
        built = build_type_scenario(bases, features, length_category=r.length_category)
        if (built["scenario_id"] != r.scenario_id or
                built["combination_size"] != int(r.combination_size) or
                _positive(bases, features) != int(r.target)):
            raise ValueError(f"Invalid canonical scenario or target in job {r.job_id}")
        expected = f"{split}/{r.length_category}/{r.job_id}"
        if str(r.output_relpath).replace("\\", "/") != expected:
            raise ValueError(f"Unexpected path in {r.job_id}")
        quota = int(r.quota)
        if quota <= 0 or quota != float(r.quota):
            raise ValueError("Invalid quota")
        jobs.append({
            "job_id": str(r.job_id), "split": split, "length": r.length_category,
            "bases": bases, "features": features, "quota": quota,
            "seed": int(r.generation_seed), "target": int(r.target),
            "output": DATASETS / expected,
        })
    for length in LENGTHS:
        length_jobs = [j for j in jobs if j["length"] == length]
        total = sum(j["quota"] for j in length_jobs)
        positives = sum(j["quota"] for j in length_jobs if j["target"] == 1)
        if not total or total % 2 or positives != total // 2:
            raise ValueError(f"Target is not exactly 50/50 in {split}/{length}")
        counts = Counter()
        for j in length_jobs:
            if not j["target"]:
                for label, enabled in _labels(j["bases"], j["features"]).items():
                    if enabled:
                        counts[label] += j["quota"]
        missing = set(OTHER_LABELS) - set(counts)
        if missing:
            raise ValueError(f"Missing secondary negative labels in {split}/{length}: {sorted(missing)}")
    return jobs


def _audit_job(job, output_override=None):
    out = Path(output_override) if output_override is not None else job["output"]
    summary_path = out / "request_summary.json"
    files = sorted(out.rglob("part-*.parquet")) if out.exists() else []
    if not summary_path.is_file() or not files:
        raise FileNotFoundError(f"Missing/incomplete output: {out}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key, wanted in (("total_series", job["quota"]),
                        ("requested_num_series", job["quota"]),
                        ("base_components", job["bases"]),
                        ("feature_components", job["features"]),
                        ("seed", job["seed"]), ("shard_count", len(files))):
        if summary.get(key) != wanted:
            raise ValueError(f"{out}: summary mismatch {key}: {summary.get(key)} != {wanted}")
    seen = set()
    for path in files:
        f = pd.read_parquet(path)  # One shard only; never load entire split.
        missing = REQUIRED_PARQUET - set(f.columns)
        if f.empty or missing:
            raise ValueError(f"{path}: empty/missing columns {sorted(missing)}")
        for sid, s in f.groupby("series_id", sort=False):
            sid = int(sid)
            if sid in seen:
                raise ValueError(f"Repeated series_id in job {job['job_id']}: {sid}")
            seen.add(sid)
            actual_length = len(s)
            lower, upper = LENGTHS[job["length"]]
            if not lower <= actual_length <= upper:
                raise ValueError(f"Wrong series length {actual_length} for {job['length']}")
            if s["time"].isna().any() or not s["time"].is_unique:
                raise ValueError(f"Invalid timestamps, series_id={sid}")
            if not np.isfinite(pd.to_numeric(s["data"], errors="coerce").to_numpy(float)).all():
                raise ValueError(f"Nonfinite series values, series_id={sid}")
            if not pd.to_numeric(s["length"], errors="coerce").eq(actual_length).all():
                raise ValueError(f"Metadata length mismatch, series_id={sid}")
            for col, expected in (("base_components", job["bases"]),
                                  ("feature_components", job["features"])):
                if any(_json_list(val) != expected for val in s[col].unique()):
                    raise ValueError(f"Wrong {col}, series_id={sid}")
            for col, expected in (("combination_size", len(job["bases"]) + len(job["features"])),
                                  ("generation_seed", job["seed"]),
                                  ("is_stationary", job["target"])):
                if not pd.to_numeric(s[col], errors="coerce").eq(expected).all():
                    raise ValueError(f"Mismatch {col}: {job['job_id']}/series_id={sid}")
    if len(seen) != job["quota"]:
        raise ValueError(f"Job {job['job_id']}: {len(seen)} vs {job['quota']} series")
    return len(seen)


def command_generate(args):
    jobs = _read_jobs(args.split)
    if args.max_jobs is not None:
        if args.max_jobs < 1:
            raise ValueError("--max-jobs must be >=1")
        jobs = jobs[:args.max_jobs]
    print(f"{args.split}: {len(jobs)} jobs, {sum(j['quota'] for j in jobs)} series")
    for i, job in enumerate(jobs, start=1):
        out = job["output"]
        print(f"[{i}/{len(jobs)}] {job['length']} target={job['target']} "
              f"{job['bases']} + {job['features']} x{job['quota']} => {out}")
        if args.dry_run:
            continue
        if out.exists():
            if _audit_job(job) != job["quota"]:
                raise RuntimeError(f"Invalid existing job: {out}")
            print("  Already complete and audited — skipping")
            continue
        partial = out.with_name(out.name + ".partial")
        if partial.exists():
            raise FileExistsError(f"Incomplete prior generation: {partial}; inspect it manually")
        from betise.scenario_output import generate_requested_dataset_to_parquet
        # Write into temporary job dir, verify, then atomically publish output.
        partial.parent.mkdir(parents=True, exist_ok=True)
        generate_requested_dataset_to_parquet(
            output_dir=partial, base_components=job["bases"],
            feature_components=job["features"], num_series=job["quota"],
            categorical_mode="sampled", variants_per_type=min(3, job["quota"]),
            length_range=LENGTHS[job["length"]], length_category=job["length"],
            seed=job["seed"], shard_size=min(100, job["quota"]),
        )
        _audit_job(job, output_override=partial)
        partial.rename(out)
        print("  GENERATED + AUDITED")
    print("Dry run complete; no data saved" if args.dry_run else
          "Generation completed for selected jobs; run audit --require-complete for both splits")


def command_audit(args):
    splits = SPLITS if args.split == "all" else (args.split,)
    has_missing = False
    for split in splits:
        jobs = _read_jobs(split)
        checked = positives = negatives = 0
        missing = []
        for job in jobs:
            if not job["output"].exists():
                missing.append(job["job_id"])
                continue
            n = _audit_job(job)
            checked += n
            if job["target"]:
                positives += n
            else:
                negatives += n
        planned = sum(j["quota"] for j in jobs)
        print(f"{split}: audited {checked}/{planned} series; "
              f"positive={positives} negative={negatives}; missing jobs={len(missing)}")
        if missing:
            has_missing = True
        if not missing and positives != negatives:
            raise RuntimeError(f"Actual {split} target classes are unbalanced")
    if has_missing and args.require_complete:
        raise SystemExit("Incomplete dataset — audit failed")
    print("All generated data passed audit" + (" (incomplete)" if has_missing else " (complete)"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("plan", help="Allocate per-scenario quotas using MILP")
    a.add_argument("--train-per-length", type=int, required=True)
    a.add_argument("--validation-per-length", type=int, required=True)
    a.add_argument("--max-size", type=int, choices=(3, 4, 5), default=4)
    a.add_argument("--seed", type=int, default=420000)
    a.add_argument("--dry-run", action="store_true")
    b = sub.add_parser("generate", help="Generate new Parquet jobs from the saved plan")
    b.add_argument("--split", choices=SPLITS, required=True)
    b.add_argument("--max-jobs", type=int)
    b.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("audit", help="Verify generated Parquet jobs and stationarity labels")
    c.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    c.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    {"plan": command_plan, "generate": command_generate, "audit": command_audit}[args.command](args)


if __name__ == "__main__":
    main()
