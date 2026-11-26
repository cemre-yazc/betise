"""Train BeTiSe localization on COMPLETE time series (no windowing).

Run from the BeTiSe repository root after placing the three Python files in
model/regime_pointwise/:

    python -m model.regime_pointwise.train_hybrid \
        --train-root PATH_TO_TRAIN --val-root PATH_TO_VALIDATION \
        --epochs 30 --lr 0.0001 --name cnn-bilstm-regime-pointwise

For each full series, inputs are (1,T,1); targets are (1,T,6).
- Three anomaly heads: ordinary pointwise BCEWithLogitsLoss.
- Three shift heads: one unrestricted regime-count score per timestep.
  For ground-truth K shifts, derive binary logits for k=1,...,K+1:
      logit_k(t) = (score(t) - (k - 0.5)) / temperature
      target_k(t) = 1[regime_count(t) >= k]
  Average ordinary pointwise BCE over the K+1 masks; the all-zero K+1 mask
  penalizes a nonexistent next shift. No positive/negative class reweighting.
- Feature losses are averaged equally over the six localization targets.
- Validation computes exact per-timestep Precision/Recall/F1 without tolerance.
  For shifts, metrics pool the implied binary masks across shift levels,
  including levels predicted but absent in the truth (false positives).
- best_loc_f1.pt tracks exact macro F1, not event/tolerance F1.

Full-length BiLSTM backpropagation consumes more memory than window training.
Batch size is fixed at 1 because series lengths vary; gradient clipping and
explicit nonfinite-gradient handling are retained from the prior experiment.
Old 8-label checkpoints are deliberately incompatible with this model.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .cnn_bilstm_hybrid import BeTiSeLocalizationModel
from .data_loader import LOC_LABELS, ParquetSeriesDataset, ShardShuffleSampler

HERE = Path(__file__).resolve().parent
ANOMALY_COUNT = 3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-root", type=Path, required=True)
    p.add_argument("--val-root", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.5,
                   help="Soft ordinal-threshold temperature for shift BCE")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Probability threshold for anomaly masks; shift levels use 0.5, 1.5, ...")
    p.add_argument("--max-nonfinite-per-epoch", type=int, default=5)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--max-train", type=int, default=None,
                   help="Debug only: train on the first N full series")
    p.add_argument("--max-val", type=int, default=None,
                   help="Debug only: validate on the first N full series")
    p.add_argument("--name", default="cnn-bilstm-regime-pointwise")
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--project", default="betise-localization")
    p.add_argument("--detect-anomaly", action="store_true",
                   help="Slow PyTorch backward diagnosis")
    args = p.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.log_every < 1:
        p.error("epochs, lr and log-every must be positive")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        p.error("temperature must be positive and finite")
    if not 0 < args.threshold < 1:
        p.error("threshold must be in (0,1)")
    if args.max_nonfinite_per_epoch < 0:
        p.error("max-nonfinite-per-epoch must be nonnegative")
    for attr in ("max_train", "max_val"):
        if getattr(args, attr) is not None and getattr(args, attr) < 1:
            p.error(f"{attr} must be >= 1")
    return args


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pointwise_regime_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Six equal-weight feature losses, with shift-wise binary BCE supervision.

    Shape: (B,T,6). Full series only; B=1 avoids mixing unequal K counts.
    The first three outputs are binary logits, last three are real-valued
    cumulative regime-count scores. No fixed maximum number of shift levels.
    """
    if predictions.shape != targets.shape or predictions.ndim != 3:
        raise ValueError(f"Prediction/target shape mismatch: {predictions.shape}, {targets.shape}")
    if predictions.shape[-1] != len(LOC_LABELS) or predictions.shape[0] != 1:
        raise ValueError("Expected full-series (1,T,6) predictions and targets")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    if not torch.isfinite(predictions).all().item() or not torch.isfinite(targets).all().item():
        raise FloatingPointError("Nonfinite predictions or targets")

    losses: dict[str, torch.Tensor] = {}
    for j, name in enumerate(LOC_LABELS):
        if j < ANOMALY_COUNT:
            truth = targets[..., j]
            if not torch.all((truth == 0) | (truth == 1)).item():
                raise ValueError(f"Anomaly target {name} must be binary")
            losses[name] = F.binary_cross_entropy_with_logits(
                predictions[..., j], truth
            )
        else:
            truth = targets[..., j]
            if not torch.all((truth >= 0) & (truth == truth.round())).item():
                raise ValueError(f"Shift target {name} must be an integer >= 0")

            # K is obtained from labels for TRAINING LOSS only, never for inference.
            k_real = int(truth.max().item())
            levels = torch.arange(
                1, k_real + 2, device=truth.device, dtype=predictions.dtype
            )
            thresholds = levels - 0.5
            binary_logits = (
                predictions[..., j].unsqueeze(-1) - thresholds
            ) / temperature
            binary_targets = (truth.unsqueeze(-1) >= levels).to(predictions.dtype)

            # Equivalent to one ordinary pointwise BCE for EACH shift mask,
            # plus one additional all-negative mask, averaged over masks.
            losses[name] = F.binary_cross_entropy_with_logits(
                binary_logits, binary_targets
            )

    total_loss = torch.stack(tuple(losses.values())).mean()
    if not torch.isfinite(total_loss).item():
        raise FloatingPointError("Nonfinite localization loss")
    return total_loss, losses


def decode_shift_count(scores: torch.Tensor) -> torch.Tensor:
    """Inference-only nearest integer count: boundaries at 0.5,1.5,... ."""
    return torch.floor(scores.float() + 0.5).clamp(min=0).to(torch.int64)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "support": int(tp + fn),
    }


def _update_counts(
    accumulator: np.ndarray,
    true_value: np.ndarray,
    pred_value: np.ndarray,
    is_shift: bool,
) -> None:
    """Add pointwise counts over all implicit binary shift masks.

    For cumulative integer counts a,b at one timestep, binary masks over
    k=1,2,... give TP=min(a,b), FP=max(b-a,0), FN=max(a-b,0).
    This is EXACTLY the result of flattening the thresholded binary masks,
    including predicted levels that have no corresponding true shift.
    """
    if is_shift:
        accumulator[0] += np.minimum(true_value, pred_value).sum(dtype=np.int64)
        accumulator[1] += np.maximum(pred_value - true_value, 0).sum(dtype=np.int64)
        accumulator[2] += np.maximum(true_value - pred_value, 0).sum(dtype=np.int64)
    else:
        true_pos, pred_pos = true_value.astype(bool), pred_value.astype(bool)
        accumulator[0] += np.logical_and(true_pos, pred_pos).sum(dtype=np.int64)
        accumulator[1] += np.logical_and(~true_pos, pred_pos).sum(dtype=np.int64)
        accumulator[2] += np.logical_and(true_pos, ~pred_pos).sum(dtype=np.int64)


@torch.no_grad()
def evaluate(model, series_dataset, device, args) -> dict:
    model.eval()
    totals = {label: np.zeros(3, dtype=np.int64) for label in LOC_LABELS}
    # Optional F1 for each individual shift level k across the entire val set.
    level_totals: dict[str, dict[int, np.ndarray]] = {
        label: {} for label in LOC_LABELS[ANOMALY_COUNT:]
    }
    exact_regime_hits = {label: 0 for label in LOC_LABELS[ANOMALY_COUNT:]}
    abs_regime_errors = {label: 0 for label in LOC_LABELS[ANOMALY_COUNT:]}
    n_timesteps = 0
    loss_total = 0.0

    for i in range(len(series_dataset)):
        item = series_dataset[i]
        x = item["x"].unsqueeze(0).to(device)
        y = item["y_loc"].unsqueeze(0).to(device)
        out = model(x).float()
        if not torch.isfinite(out).all().item():
            raise FloatingPointError(f"Nonfinite validation output: {item['sample_id']}")
        loss, _ = pointwise_regime_loss(out, y, args.temperature)
        loss_total += float(loss.item())

        output = out[0].cpu()
        true = item["y_loc"].numpy()
        n_timesteps += len(true)
        for j, name in enumerate(LOC_LABELS):
            if j < ANOMALY_COUNT:
                predicted = (torch.sigmoid(output[:, j]) >= args.threshold).numpy()
                actual = true[:, j].astype(bool)
                _update_counts(totals[name], actual, predicted, is_shift=False)
            else:
                # Only the model score determines the predicted number of shifts.
                predicted = decode_shift_count(output[:, j]).numpy()
                actual = true[:, j].astype(np.int64)
                _update_counts(totals[name], actual, predicted, is_shift=True)
                exact_regime_hits[name] += int(np.count_nonzero(predicted == actual))
                abs_regime_errors[name] += int(np.abs(predicted - actual).sum())

                # Distinct shift-level pointwise F1, aggregated across series.
                # K for EVALUATION metrics may use ground truth; not inference.
                highest_level = max(int(predicted.max()), int(actual.max()))
                for k in range(1, highest_level + 1):
                    level = level_totals[name].setdefault(
                        k, np.zeros(3, dtype=np.int64)
                    )
                    _update_counts(level, actual >= k, predicted >= k, is_shift=False)

    per_label = {name: _prf(*totals[name].tolist()) for name in LOC_LABELS}
    for name in LOC_LABELS[ANOMALY_COUNT:]:
        per_label[name]["regime_exact_accuracy"] = exact_regime_hits[name] / max(n_timesteps, 1)
        per_label[name]["regime_count_mae"] = abs_regime_errors[name] / max(n_timesteps, 1)
        per_label[name]["shift_levels"] = {
            str(k): _prf(*counts.tolist())
            for k, counts in sorted(level_totals[name].items())
        }

    # Macro: equal feature importance, and exclude features with no GT
    # positive timesteps, matching the prior debug-friendly convention.
    supported = [v["f1"] for v in per_label.values() if v["support"] > 0]
    macro = float(np.mean(supported)) if supported else 0.0
    all_counts = np.sum(np.stack(list(totals.values()), axis=0), axis=0)
    micro = float(_prf(*all_counts.tolist())["f1"])
    return {
        "val_loss": loss_total / max(len(series_dataset), 1),
        "exact_macro_f1": macro,
        "exact_micro_f1": micro,
        "per_label": per_label,
    }


def stable_clip_gradients(model: torch.nn.Module, max_norm: float = 1.0) -> tuple[float, list[str]]:
    """Clip finite gradients, with float64 fallback for norm overflow."""
    named = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
    bad = [name for name, grad in named if not torch.isfinite(grad).all().item()]
    if bad:
        return math.inf, bad
    if not named:
        raise RuntimeError("No gradients in training step")
    try:
        n = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm, error_if_nonfinite=True
        )
        return float(n.item()), []
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
        with torch.no_grad():
            norms = torch.stack([
                torch.linalg.vector_norm(grad.detach().double())
                for _, grad in named
            ])
            norm64 = float(torch.linalg.vector_norm(norms).item())
            if not math.isfinite(norm64):
                raise FloatingPointError("Gradient norm nonfinite even in float64") from exc
            factor = min(1.0, max_norm / (norm64 + 1e-6))
            for _, grad in named:
                grad.mul_(factor)
            print(f"Gradient norm diagnostic: norm64={norm64:.3e}", flush=True)
            return norm64, []


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, model, optimizer, epoch: int, step: int, best: dict, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": step,
        "best": best,
        "rng_state": _rng_state(),
        "model_config": {
            "cnn_channels": 64, "kernel_size": 7,
            "hidden_size": 64, "dropout": 0.1, "num_labels": len(LOC_LABELS),
        },
        "training_args": vars(args),
        "loc_labels": LOC_LABELS,
        "target_scheme": "binary_anomalies_ordinal_regime_counts_v1",
    }, tmp)
    tmp.replace(path)


def train_epoch(model, loader, optimizer, device, args, run, step: int):
    model.train()
    loss_sum, successful, skipped = 0.0, 0, 0
    feature_sums = {name: 0.0 for name in LOC_LABELS}
    for batch_idx, item in enumerate(loader, 1):
        x = item["x"].to(device)
        y = item["y_loc"].to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(x)
        loss, per_feature_loss = pointwise_regime_loss(output, y, args.temperature)

        if args.detect_anomaly:
            with torch.autograd.detect_anomaly(check_nan=True):
                loss.backward()
        else:
            loss.backward()

        grad_norm, bad = stable_clip_gradients(model, max_norm=1.0)
        if bad:
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            print(
                f"SKIP nonfinite gradient | batch={batch_idx} "
                f"sample={item['sample_id'][0]} parameters={bad}",
                flush=True,
            )
            if skipped > args.max_nonfinite_per_epoch:
                raise RuntimeError("Nonfinite-gradient safety limit exceeded")
            continue

        optimizer.step()
        step += 1
        successful += 1
        loss_sum += float(loss.item())
        for label, value in per_feature_loss.items():
            feature_sums[label] += float(value.item())

        if batch_idx % args.log_every == 0:
            print(
                f"  batch={batch_idx}/{len(loader)} step={step} "
                f"loss={loss.item():.5f} grad_norm={grad_norm:.3e} "
                f"skipped={skipped}",
                flush=True,
            )
            if run is not None:
                run.log(
                    {"train/step_loss": float(loss.item()), "train/global_step": step},
                    step=step,
                )

    if successful == 0:
        raise RuntimeError("All training series were skipped")
    return (
        loss_sum / successful,
        {k: v / successful for k, v in feature_sums.items()},
        step,
        skipped,
    )


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = (
        args.checkpoint_dir or HERE / "checkpoints" / args.name
    ).expanduser().resolve()
    if args.train_root.resolve() == args.val_root.resolve():
        raise ValueError("Train and validation roots must differ")
    if not args.resume and checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite checkpoints in {checkpoint_dir}; use --resume "
            "or choose another --name"
        )
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.resume}")

    train_full = ParquetSeriesDataset(args.train_root)
    val_full = ParquetSeriesDataset(args.val_root)
    train = train_full
    if args.max_train is not None:
        train = Subset(train_full, range(min(args.max_train, len(train_full))))
    if args.max_val is not None:
        val_full = Subset(val_full, range(min(args.max_val, len(val_full))))
    if args.max_train is None:
        loader = DataLoader(
            train, batch_size=1, sampler=ShardShuffleSampler(train_full), num_workers=0
        )
    else:
        loader = DataLoader(train, batch_size=1, shuffle=True, num_workers=0)

    model = BeTiSeLocalizationModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch, step = 1, 0
    best = {"loss": float("inf"), "exact_macro_f1": -1.0}

    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if tuple(state.get("loc_labels", ())) != LOC_LABELS:
            raise ValueError("Localization labels mismatch; cannot resume old 8-channel experiment")
        if state.get("target_scheme") != "binary_anomalies_ordinal_regime_counts_v1":
            raise ValueError("Checkpoint target scheme mismatch")
        if abs(state.get("training_args", {}).get("temperature", args.temperature) - args.temperature) > 1e-12:
            raise ValueError("Temperature mismatch while resuming")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        start_epoch = int(state["epoch"]) + 1
        step = int(state.get("global_step", 0))
        best = state.get("best", best)
        restore_rng(state.get("rng_state"))
        print(f"Resumed from epoch {start_epoch - 1}", flush=True)

    print(
        f"Device: {device} | train series: {len(train)} | val series: {len(val_full)} "
        f"| FULL-SERIES | temperature: {args.temperature}",
        flush=True,
    )
    print("Targets:", ", ".join(LOC_LABELS), flush=True)

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=args.project, name=args.name, config=vars(args))

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            started = time.perf_counter()
            train_loss, train_feature_losses, step, skipped = train_epoch(
                model, loader, optimizer, device, args, run, step
            )
            metrics = evaluate(model, val_full, device, args)
            new_best_loss = metrics["val_loss"] < best["loss"]
            new_best_loc = metrics["exact_macro_f1"] > best["exact_macro_f1"]
            if new_best_loss:
                best["loss"] = metrics["val_loss"]
            if new_best_loc:
                best["exact_macro_f1"] = metrics["exact_macro_f1"]

            if new_best_loss:
                save_checkpoint(
                    checkpoint_dir / "best_loss.pt", model, optimizer,
                    epoch, step, best, args,
                )
            if new_best_loc:
                save_checkpoint(
                    checkpoint_dir / "best_loc_f1.pt", model, optimizer,
                    epoch, step, best, args,
                )
            save_checkpoint(
                checkpoint_dir / "last.pt", model, optimizer,
                epoch, step, best, args,
            )

            elapsed = time.perf_counter() - started
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} "
                f"val_loss={metrics['val_loss']:.4f} "
                f"exact_macro_F1={metrics['exact_macro_f1']:.4f} "
                f"exact_micro_F1={metrics['exact_micro_f1']:.4f} "
                f"skipped={skipped} time={elapsed:.0f}s"
                + (" | BEST LOSS" if new_best_loss else "")
                + (" | BEST POINTWISE F1" if new_best_loc else ""),
                flush=True,
            )
            for name, values in metrics["per_label"].items():
                print(
                    f"  {name}: precision={values['precision']:.3f} "
                    f"recall={values['recall']:.3f} F1={values['f1']:.3f}",
                    flush=True,
                )

            if run is not None:
                logs = {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": metrics["val_loss"],
                    "val/exact_macro_f1": metrics["exact_macro_f1"],
                    "val/exact_micro_f1": metrics["exact_micro_f1"],
                    "train/nonfinite_skipped": skipped,
                }
                for label in LOC_LABELS:
                    logs[f"train/{label}_loss"] = train_feature_losses[label]
                    for key in ("precision", "recall", "f1"):
                        logs[f"val/{label}_{key}"] = metrics["per_label"][label][key]
                run.log(logs, step=step)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
