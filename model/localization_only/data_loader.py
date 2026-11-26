"""Full-series BeTiSe Parquet loader for six pointwise localization targets.

Three anomaly targets are binary masks at every timestep. Three structural
shift targets are integer cumulative regime counts (0, 1, 2, ...).
Each complete series is normalized, returned intact and never windowed.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler


LOC_LABELS = (
    "point_anomaly",
    "collective_anomaly",
    "contextual_anomaly",
    "mean_shift",
    "variance_shift",
    "trend_shift",
)

EVENT_COLUMNS = {
    "point_anomaly": "point_anom_label",
    "collective_anomaly": "collect_anom_label",
    "contextual_anomaly": "context_anom_label",
    "mean_shift": "mean_shift_label",
    "variance_shift": "variance_shift_label",
    "trend_shift": "trend_shift_label",
}

READ_COLUMNS = {
    "series_id", "time", "data", "feature_components", *EVENT_COLUMNS.values()
}
REQUIRED_COLUMNS = {"series_id", "data"}


def _feature_set(value: Any) -> set[str] | None:
    """Parse canonical component metadata; None means metadata unavailable."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return {str(x) for x in value.tolist()}
    if isinstance(value, (list, tuple, set)):
        return {str(x) for x in value}
    if isinstance(value, str):
        s = value.strip()
        if not s or s.lower() in {"none", "nan"}:
            return None
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(s)
            except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, (list, tuple, set)):
                return {str(x) for x in parsed}
            if isinstance(parsed, str):
                return {parsed}
        # Conservative fallback for single component strings.
        if "," not in s and "[" not in s:
            return {s.strip(" '\"")}
        raise ValueError(f"Could not parse feature_components: {s[:120]}")
    try:
        if pd.isna(value):
            return None
    except (ValueError, TypeError):
        pass
    return None


def _event_values(df: pd.DataFrame, feature: str, enabled: set[str] | None) -> np.ndarray:
    col = EVENT_COLUMNS[feature]
    n = len(df)
    expected = enabled is not None and feature in enabled
    if col not in df.columns:
        if expected:
            raise ValueError(f"Feature {feature} is declared but required column {col} is missing")
        return np.zeros(n, dtype=np.float64)

    values = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    if expected and not np.isfinite(values).all():
        raise ValueError(f"Invalid values in expected column {col}")
    if not expected:
        # For absent features, some concatenated Parquet shards contain NaN
        # in their not-applicable columns. Those missing entries mean zero.
        values = np.nan_to_num(values, nan=0.0)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in {col}")
    if enabled is not None and feature not in enabled and np.any(values != 0):
        raise ValueError(f"Nonzero {col} without feature {feature} in metadata")
    return values


def _regime_counts(values: np.ndarray, name: str) -> np.ndarray:
    """Validate and preserve a whole-series cumulative shift count label.

    Generator labels must begin at zero, be integer-valued, and increase by
    exactly one at each permanent shift. In particular, a second shift does
    not reset the first shift's binary mask.
    """
    if (values < 0).any() or not np.array_equal(values, np.rint(values)):
        raise ValueError(f"{name}: regime counts must be nonnegative integers")
    if values[0] != 0:
        raise ValueError(f"{name}: full-series regime labels must start at zero")
    steps = np.diff(values)
    if not np.all((steps == 0) | (steps == 1)):
        raise ValueError(f"{name}: regime counts must advance by 0 or 1")
    return values.astype(np.float32)


def targets_from_frame(df: pd.DataFrame) -> dict[str, Any]:
    """Return normalized full-series input and six pointwise targets."""
    if not REQUIRED_COLUMNS.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(REQUIRED_COLUMNS - set(df.columns))}")
    if not len(df):
        raise ValueError("Empty series")
    if "time" in df.columns:
        df = df.sort_values("time", kind="stable")

    raw = pd.to_numeric(df["data"], errors="coerce").to_numpy(np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite raw signal values")
    mean, std = float(raw.mean()), float(raw.std())
    if not np.isfinite([mean, std]).all():
        raise ValueError("Nonfinite normalization statistics")
    normalized = (raw - mean) / std if std > 1e-8 else np.zeros_like(raw)
    x = normalized.astype(np.float32)[:, None]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite normalized float32 signal")

    features = _feature_set(df["feature_components"].iloc[0]) if "feature_components" in df else None
    point = (_event_values(df, "point_anomaly", features) > 0).astype(np.float32)
    collective = (_event_values(df, "collective_anomaly", features) > 0).astype(np.float32)
    contextual = (_event_values(df, "contextual_anomaly", features) > 0).astype(np.float32)
    mean_shift = _regime_counts(_event_values(df, "mean_shift", features), "mean_shift")
    variance_shift = _regime_counts(_event_values(df, "variance_shift", features), "variance_shift")
    trend_shift = _regime_counts(_event_values(df, "trend_shift", features), "trend_shift")

    y = np.stack(
        (point, collective, contextual, mean_shift, variance_shift, trend_shift),
        axis=-1,
    )
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite localization targets")
    return {"x": torch.from_numpy(x.copy()), "y_loc": torch.from_numpy(y.copy())}


class ParquetSeriesDataset(Dataset):
    """Lazy full-series Parquet dataset (num_workers=0 recommended)."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        self.files = sorted(self.root.rglob("*.parquet"))
        if not self.files:
            raise FileNotFoundError(f"No Parquet files under {self.root}")

        self.index: list[tuple[int, int, int, Any]] = []
        self.shard_ranges: list[tuple[int, int]] = []
        for file_idx, path in enumerate(self.files):
            try:
                ids = pd.read_parquet(path, columns=["series_id"])["series_id"].to_numpy()
            except Exception as exc:
                raise ValueError(f"Cannot read series_id in {path}") from exc
            if len(ids) == 0:
                raise ValueError(f"Empty shard: {path}")
            starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
            stops = np.r_[starts[1:], len(ids)]
            shard_ids = [ids[int(s)].item() if hasattr(ids[int(s)], "item") else ids[int(s)] for s in starts]
            if len(shard_ids) != len(set(shard_ids)):
                raise ValueError(f"Non-contiguous series_id values in {path}")
            range_start = len(self.index)
            self.index.extend((file_idx, int(s), int(e), sid) for s, e, sid in zip(starts, stops, shard_ids))
            self.shard_ranges.append((range_start, len(self.index)))
        self._cached_file_idx: int | None = None
        self._cached_df: pd.DataFrame | None = None

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        file_idx, start, stop, sid = self.index[idx]
        if self._cached_file_idx != file_idx:
            path = self.files[file_idx]
            import pyarrow.parquet as pq
            available = set(pq.ParquetFile(path).schema_arrow.names)
            missing = REQUIRED_COLUMNS - available
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            self._cached_df = pd.read_parquet(path, columns=sorted(READ_COLUMNS & available))
            self._cached_file_idx = file_idx
        assert self._cached_df is not None
        frame = self._cached_df.iloc[start:stop]
        sample = targets_from_frame(frame)
        sample["sample_id"] = f"{self.files[file_idx].relative_to(self.root)}::{sid}"
        return sample


class ShardShuffleSampler(Sampler[int]):
    """Shuffle shards and their contained series; minimize Parquet rereads.

    Since each series belongs to exactly one shard, this visits every series
    exactly once per epoch, without requiring global random file access.
    """

    def __init__(self, dataset: ParquetSeriesDataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self):
        shard_order = torch.randperm(len(self.dataset.shard_ranges)).tolist()
        for shard_idx in shard_order:
            start, stop = self.dataset.shard_ranges[shard_idx]
            for offset in torch.randperm(stop - start).tolist():
                yield start + offset


