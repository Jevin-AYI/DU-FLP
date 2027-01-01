"""Run the locked-in DU-FLP experiment suite with `python run.py`.

Examples:
  python run.py                        # Default 4 paper modes (local, global, fixed, owner_mean)
  python run.py --all-arms             # Full 13-arm canonical control & single-factor ablation suite
  python run.py --include-synth        # Also include controlled HetDrift_12f_2c stream
  python run.py --datasets SEA_sudden_20000_3f_2c --all-arms

Outputs (inside results/run_<timestamp>/):
  - summary.csv          : Full-stream and post-calibration Accuracy, Macro-F1, G-mean, runtime
  - signals_summary.csv  : Per-stream & equal-weighted Table-12 gate activation and column coverage (%)
                           (Residual only, Marginal only, Both, Memory only, Columns above base)
                           computed automatically for `local` without requiring `--diagnostics`.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import gzip
import hashlib
import json
import platform
import time
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from itertools import islice
from pathlib import Path
import numpy as np

from datasets import SPECS
from duflp import Config, DUFLP, VALID_MODES
from metrics import macro_metrics

ROOT = Path(__file__).resolve().parent
DEFAULT_MODES = ("local", "global", "fixed", "owner_mean")
ALL_ARMS = (
    "local",
    "replay",
    "permute",
    "global",
    "fixed_base",
    "fixed",
    "fixed_upper",
    "w1_only",
    "no_w1",
    "no_utility",
    "no_memory",
    "no_history",
    "owner_mean",
)
TRACE_KEYS = ("delta", "z_marg", "z_cond", "z", "evidence", "memory", "rho", "utility", "pi", "proposed", "effective")

EXTENDED_ALIASES = {
    "local": "DU-FLP",
    "global": "DU-FLP-Global",
    "fixed": "DU-FLP-Fixed",
    "owner_mean": "Owner-Mean",
    "replay": "Replay",
    "permute": "Permute",
    "fixed_base": "DU-FLP-Fixed (Base)",
    "fixed_upper": "DU-FLP-Fixed (Upper)",
    "w1_only": "W1-Gate",
    "no_w1": "w/o W1",
    "no_utility": "w/o Utility",
    "no_memory": "Utility-Only",
    "no_history": "w/o History Memory",
}

SIGNAL_PCT_KEYS = (
    "residual_only_pct",
    "marginal_only_pct",
    "both_pct",
    "total_gate_pct",
    "memory_only_pct",
    "above_base_col_pct",
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_table(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_signals_summary(path: Path, signal_rows: list[dict], *, finalize: bool = False) -> None:
    """Write per-stream Table-12 gate activation summary; append equal-weighted mean row on finalize."""
    if not signal_rows:
        return
    out_rows = list(signal_rows)
    if finalize:
        bench = [r for r in signal_rows if r["dataset"] != "HetDrift_12f_2c" and r["post_batches"] > 0]
        if not bench:
            bench = [r for r in signal_rows if r["post_batches"] > 0]
        if bench:
            mean_row = dict(
                dataset=f"All {len(bench)} streams (equal weight)",
                features="",
                columns="",
                post_batches=sum(int(r["post_batches"]) for r in bench),
            )
            for k in SIGNAL_PCT_KEYS:
                mean_row[k] = round(float(np.mean([float(r[k]) for r in bench])), 6)
            out_rows.append(mean_row)
    write_table(path, out_rows)

    if finalize:
        print("\n" + "=" * 96)
        print("GATE ACTIVATION & COLUMN COVERAGE SUMMARY (DU-FLP local, post-calibration %)")
        print("=" * 96)
        print(
            f"{'Stream':34s} | {'PostB':>6s} | {'ResOnly':>7s} | {'MargOnly':>8s} | "
            f"{'Both':>6s} | {'MemOnly':>7s} | {'AboveBase':>9s}"
        )
        print("-" * 96)
        for r in out_rows:
            if r["dataset"].startswith("All "):
                print("-" * 96)
            if r["post_batches"] > 0:
                print(
                    f"{r['dataset']:34s} | {int(r['post_batches']):6d} | "
                    f"{float(r['residual_only_pct']):7.2f} | {float(r['marginal_only_pct']):8.2f} | "
                    f"{float(r['both_pct']):6.2f} | {float(r['memory_only_pct']):7.2f} | "
                    f"{float(r['above_base_col_pct']):9.2f}"
                )
            else:
                print(
                    f"{r['dataset']:34s} | {int(r['post_batches']):6d} | "
                    f"    N/A |      N/A |    N/A |     N/A |       N/A"
                )
        print("=" * 96, flush=True)


def iter_csv_batches(f, size: int, remaining: int, d: int):
    while remaining > 0:
        lines = list(islice(f, min(size, remaining)))
        if not lines:
            return
        arr = np.loadtxt(lines, delimiter=",", comments=None, ndmin=2, dtype=np.float64)
        if arr.shape != (len(lines), d + 1) or not np.isfinite(arr).all():
            raise ValueError("Invalid CSV: blank line, incorrect dimension, NaN or infinity")
        yield arr[:, :-1], arr[:, -1]
        remaining -= len(lines)


def iter_het_synth_batches(size: int, remaining: int, seed: int = 42):
    """Controlled heterogeneous feature drift stream (HetDrift_12f_2c, d=12, C=2)."""
    rng = np.random.default_rng(seed)
    b = 0
    while remaining > 0:
        n = min(size, remaining)
        X = rng.normal(0.0, 1.0, size=(n, 12))
        if b >= 40:
            X[:, 4] += 4.0
            X[:, 5] = 2.5 * X[:, 5] - 2.0
        if b >= 90:
            X[:, 6] -= 4.5
        if b >= 140:
            X[:, 7] += 3.5 * np.sin(0.15 * b) + 3.0
        if b < 60:
            w = np.array([1.8, 1.5, 1.6, -1.4])
        elif b < 120:
            w = np.array([-2.0, 1.6, 1.6, -1.4])
        else:
            X[:, 1] += 2.5
            w = np.array([1.7, -2.1, 1.6, -1.4])
        logits = X[:, :4] @ w + 0.35 * (X[:, 0] * X[:, 1])
        probs = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.random(n) < probs).astype(np.float64)
        yield X, y
        remaining -= n
        b += 1


def export_workbook_safe(out: Path) -> None:
    """Calls make_summary_xlsx.export(out); skips cleanly if optional openpyxl is absent."""
    try:
        from make_summary_xlsx import export
        export(out)
    except ImportError:
        print("Optional openpyxl not installed. CSV outputs are complete.")


def run_one_stream(
    ds_stem: str,
    d: int,
    classes: tuple[int, ...],
    expected: int,
    out: Path,
    cfg: Config,
    args,
    *,
    csv_path: Path | None = None,
    signal_rows: list[dict] | None = None,
) -> list[dict]:
    # Ensure 'local' updates before 'replay'/'permute' if counterfactual arms are enabled
    ordered_modes = list(args.rate_modes)
    if "local" in ordered_modes and ordered_modes[0] != "local":
        ordered_modes.remove("local")
        ordered_modes.insert(0, "local")

    models = {m: DUFLP(d, classes, rate_mode=m, config=cfg, seed=args.seed) for m in ordered_modes}
    count = 0
    limit = min(expected, args.max_samples or expected)
    model_time = dict.fromkeys(ordered_modes, 0.0)
    digest = sha(csv_path) if csv_path is not None else f"synthetic_seed_{args.seed}"

    # Counters: [clip_cnt, post_batches, gate_sum, any_gate_sum, above_base_frac_sum,
    #            bias_rate_sum, alpha_sum, col_rate_sum, lmax_sum]
    counters = {m: np.zeros(9, dtype=np.float64) for m in ordered_modes}

    # Direct Table-12 signal accumulators for `local` (no --diagnostics .csv.gz needed):
    # [post_batches, res_only_sum, marg_only_sum, both_sum, mem_only_sum, above_base_col_frac_sum]
    tau_eff = float(np.sqrt(cfg.tau_z ** 2 + 2.0 * np.log(max(1, d))))
    sig_acc = np.zeros(6, dtype=np.float64)

    with ExitStack() as stack:
        if csv_path is not None:
            stream = stack.enter_context(csv_path.open(encoding="utf-8-sig", newline=""))
            header = next(csv.reader(stream))
            if len(header) != d + 1 or header[-1].strip().lower() != "class":
                raise ValueError(f"Unexpected columns in {csv_path.name}")
            feature_names = header[:-1]
            batch_gen = iter_csv_batches(stream, args.batch_size, limit, d)
        else:
            stream = None
            feature_names = [f"f{j}" for j in range(1, d + 1)]
            batch_gen = iter_het_synth_batches(args.batch_size, limit, seed=args.seed)

        def make_writer(path: Path, keys: list[str]):
            if path.suffix == ".gz":
                handle = gzip.open(path, "wt", newline="", encoding="utf8", compresslevel=2)
            else:
                handle = path.open("w", newline="", encoding="utf-8")
            w = csv.writer(stack.enter_context(handle))
            w.writerow(keys)
            return w

        preds_w, metrics_w, traces_w = {}, {}, {}
        for mode in ordered_modes:
            sub = out / ds_stem / mode
            sub.mkdir(parents=True)
            preds_w[mode] = make_writer(sub / "predictions.csv", ["row", "batch", "y_true", "y_pred"])
            metrics_w[mode] = make_writer(
                sub / "batch_metrics.csv",
                [
                    "batch", "start", "end", "n", "calibration", "accuracy", "macro_f1", "gmean",
                    "new_gate_count", "memory_mean", "utility_median", "candidate_h", "candidate_N",
                    "applied_N", "eta_min", "eta_max", "alpha_mean", "bias_rate", "lmax",
                    "max_mean_gap", "phi_sq_max", "loss_step1", "loss_step2", "loss_step3",
                    "max_grad_norm", "clip_fraction",
                ],
            )
            if args.diagnostics:
                traces_w[mode] = make_writer(sub / "features.csv.gz", ["batch", "feature_1based", *TRACE_KEYS])

        for t, (X, y_raw) in enumerate(batch_gen, 1):
            predicted = {}
            # Strict zero-leakage barrier: ALL models predict before ANY label is touched
            for mode in ordered_modes:
                tick = time.perf_counter()
                predicted[mode] = models[mode].predict(X)
                model_time[mode] += time.perf_counter() - tick

            if not np.isin(y_raw, classes).all():
                raise ValueError(f"Bad label in {ds_stem} batch {t}")
            y = y_raw.astype(np.int64)
            n = len(X)

            local_diag = None
            for mode in ordered_modes:
                model = models[mode]
                tick = time.perf_counter()
                if mode == "replay":
                    assert local_diag is not None
                    s = model.update(y, override_rates=float(local_diag["rates"].mean()))
                elif mode == "permute":
                    assert local_diag is not None
                    s = model.update(y, override_feature_rates=local_diag["effective"])
                else:
                    s = model.update(y)
                model_time[mode] += time.perf_counter() - tick

                if mode == "local":
                    local_diag = s

                yhat = predicted[mode]
                preds_w[mode].writerows(
                    (count + i, t, v, p) for i, (v, p) in enumerate(zip(y.tolist(), yhat.tolist()), 1)
                )
                a_m = macro_metrics(s["batch_cm"])
                gates = int((s["evidence"] > 0).sum())
                losses_padded = (s["losses"] + [None, None, None])[:3]
                metrics_w[mode].writerow([
                    t, count + 1, count + n, n, int(s["calibration"]),
                    a_m["accuracy"], a_m["macro_f1"], a_m["gmean"],
                    gates, float(s["memory"].mean()), float(np.median(s["utility"])),
                    s["h"], s["N"], s["actual_N"],
                    float(s["rates"].min()), float(s["rates"].max()),
                    s["alpha_mean"], s["bias_rate"], s["lmax"],
                    s["max_mean_gap"], s["phi_sq_max"], *losses_padded,
                    max(s["grad_norms"]), s["clip_count"] / float(X.size),
                ])
                if args.diagnostics:
                    traces_w[mode].writerows(
                        (t, j, *vals)
                        for j, vals in enumerate(zip(*(s[k].tolist() for k in TRACE_KEYS)), 1)
                    )

                counters[mode][0] += s["clip_count"]
                if not s["calibration"]:
                    counters[mode][1:] += [
                        1.0,
                        float(gates),
                        float(gates > 0),
                        s["actual_N"] / float(model.owner.p),
                        s["bias_rate"],
                        s["alpha_mean"],
                        float(s["rates"].mean()),
                        s["denom_spec"],
                    ]
                    if mode == "local":
                        z_cond = np.asarray(s["z_cond"], dtype=np.float64)
                        z_marg = np.asarray(s["z_marg"], dtype=np.float64)
                        ev = np.asarray(s["evidence"], dtype=np.float64)
                        mem = np.asarray(s["memory"], dtype=np.float64)
                        util = np.asarray(s["utility"], dtype=np.float64)
                        cond_cross = z_cond > tau_eff
                        marg_cross = z_marg > tau_eff
                        eta0_t = float(s.get("eta0_t", cfg.alpha0 / s["denom_spec"]))
                        above_base_cols = float((np.asarray(s["rates"], dtype=np.float64) > eta0_t + 1e-12).sum())
                        sig_acc += [
                            1.0,
                            float((cond_cross & (~marg_cross)).sum()),
                            float((marg_cross & (~cond_cross)).sum()),
                            float((cond_cross & marg_cross).sum()),
                            float(((ev <= 0.0) & (mem > 0.0) & (util > 0.0)).sum()),
                            above_base_cols / float(model.owner.p),
                        ]

            count += n
            if t % 500 == 0:
                print(f"  {ds_stem}: {count:,}/{limit:,}", flush=True)

        if count != limit or (stream is not None and limit == expected and stream.readline()):
            raise ValueError(f"{ds_stem}: unexpected row count, expected {limit}, read {count}")

    if signal_rows is not None and "local" in ordered_modes:
        post_b, res_s, marg_s, both_s, mem_s, ab_col_s = sig_acc
        denom_f = post_b * float(d)
        signal_rows.append(
            dict(
                dataset=ds_stem,
                features=d,
                columns=models["local"].owner.p,
                post_batches=int(post_b),
                residual_only_pct=round(res_s / denom_f * 100.0, 6) if post_b > 0 else None,
                marginal_only_pct=round(marg_s / denom_f * 100.0, 6) if post_b > 0 else None,
                both_pct=round(both_s / denom_f * 100.0, 6) if post_b > 0 else None,
                total_gate_pct=round((res_s + marg_s + both_s) / denom_f * 100.0, 6) if post_b > 0 else None,
                memory_only_pct=round(mem_s / denom_f * 100.0, 6) if post_b > 0 else None,
                above_base_col_pct=round(ab_col_s / post_b * 100.0, 6) if post_b > 0 else None,
            )
        )

    # Persist outputs in the user-requested mode order
    rows: list[dict] = []
    for mode in args.rate_modes:
        model = models[mode]
        sub = out / ds_stem / mode
        if int(model.cm.sum()) != count:
            raise ArithmeticError("Incomplete pooled confusion matrix")

        for name, matrix in [("confusion_matrix", model.cm), ("post_confusion_matrix", model.post_cm)]:
            write_table(
                sub / (name + ".csv"),
                [
                    dict(true_class=int(label), **{f"pred_{int(c)}": int(v) for c, v in zip(classes, row)})
                    for label, row in zip(classes, matrix)
                ],
            )

        det = model.drift
        def _val(arr, j):
            return None if arr is None else float(arr[j])

        write_table(
            sub / "reference.csv",
            [
                dict(
                    feature=j + 1,
                    name=fname,
                    center=float(model.center[j]),
                    scale=float(model.scale[j]),
                    mu_ref=_val(det.mu, j),
                    sample_sd=_val(det.sample_sd, j),
                    sigma_ref=_val(det.sigma, j),
                )
                for j, fname in enumerate(feature_names)
            ],
        )
        np.savez_compressed(
            sub / "final_model.npz",
            W=model.W,
            b=model.b,
            center=model.center,
            scale=model.scale,
            classes=np.array(classes),
            clip=cfg.clip,
            ema_lmax=model.spectral.ema_lmax,
        )

        clipped, post, gates, any_gate, coverage, bias_s, al_s, rt_s, lm_s = counters[mode]
        post_scores = macro_metrics(model.post_cm) if post else dict.fromkeys(("accuracy", "macro_f1", "gmean"))
        row = dict(
            dataset=ds_stem,
            mode=mode,
            status="complete" if count == expected else "partial",
            samples=count,
            features=d,
            classes=len(classes),
            batches=model.t,
            **macro_metrics(model.cm),
            post_samples=int(model.post_cm.sum()),
            **{"post_" + k: v for k, v in post_scores.items()},
            runtime_model_s=round(model_time[mode], 6),
            gate_fraction=(gates / (post * d)) if post else None,
            any_gate_fraction=(any_gate / post) if post else None,
            above_base_fraction=(coverage / post) if post else None,
            mean_bias_rate=(bias_s / post) if post else None,
            clipping_fraction=clipped / float(count * d),
            batch_size=args.batch_size,
            sha256=digest,
            mean_alpha=(al_s / post) if post else None,
            mean_col_rate=(rt_s / post) if post else None,
            mean_lmax=(lm_s / post) if post else None,
        )
        save_json(
            sub / "metadata.json",
            dict(
                summary=row,
                config=asdict(cfg),
                class_order=list(classes),
                features=feature_names,
                class_counts=model.cm.sum(axis=1).tolist(),
                preprocessing="causal-online-welford",
                columns=model.owner.p,
            ),
        )
        print(
            f"  {mode:11s} Acc={row['accuracy']:.6f}  Macro-F1={row['macro_f1']:.6f}  "
            f"G-mean={row['gmean']:.6f}  alpha={row['mean_alpha'] or 0.0:.3f}",
            flush=True,
        )
        rows.append(row)
    return rows


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--rate-modes", nargs="+", choices=VALID_MODES, default=list(DEFAULT_MODES))
    parser.add_argument("--all-arms", action="store_true", help="Run all 13 canonical control & ablation arms")
    parser.add_argument("--include-synth", action="store_true", help="Also run controlled HetDrift_12f_2c stream")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-samples", type=int, help="Debug only")
    parser.add_argument("--diagnostics", action="store_true", help="Save per-feature traces (.csv.gz)")
    parser.add_argument("--tau-z", type=float, default=1.8)
    parser.add_argument("--decay", type=float, default=0.95)
    parser.add_argument("--kappa", type=float, default=6.0)
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--alpha0", type=float, default=0.40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.all_arms:
        args.rate_modes = list(ALL_ARMS)
    if args.batch_size < 1 or (args.max_samples is not None and args.max_samples < 1):
        parser.error("batch-size and max-samples must be positive")
    if len(set(args.rate_modes)) != len(args.rate_modes):
        parser.error("Duplicate mode in --rate-modes")
    if any(m in args.rate_modes for m in ("replay", "permute")) and "local" not in args.rate_modes:
        parser.error("Counterfactual modes 'replay' and 'permute' require 'local' in --rate-modes")

    selected = (
        list(SPECS.keys())
        if args.datasets == ["all"]
        else [s if s.endswith(".csv") else s + ".csv" for s in args.datasets]
    )
    if len(set(selected)) != len(selected):
        parser.error("Duplicate dataset in --datasets")
    for fname in selected:
        if fname not in SPECS or not (args.data_dir / fname).is_file():
            parser.error(f"Unknown or missing dataset: {args.data_dir / fname}")

    cfg = Config(tau_z=args.tau_z, decay=args.decay, kappa=args.kappa, K=args.K, alpha0=args.alpha0)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.output_dir / (("DEBUG_" if args.max_samples else "run_") + stamp)
    out.mkdir(parents=True)
    print("Output:", out, flush=True)
    print("Config:", cfg, flush=True)
    print("Modes :", args.rate_modes, flush=True)

    file_list = (["HetDrift_12f_2c.csv"] if args.include_synth else []) + selected
    save_json(
        out / "settings.json",
        dict(
            config=asdict(cfg),
            modes=args.rate_modes,
            files=file_list,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
            diagnostics=args.diagnostics,
            seed=args.seed,
            python=platform.python_version(),
            numpy=np.__version__,
            source_sha256={p.name: sha(p) for p in sorted(ROOT.glob("*.py"))},
        ),
    )

    rows: list[dict] = []
    signal_rows: list[dict] = []
    if args.include_synth:
        print("[0/synth] HetDrift_12f_2c (controlled heterogeneous drift)", flush=True)
        rows.extend(
            run_one_stream(
                "HetDrift_12f_2c", 12, (0, 1), 20000, out, cfg, args,
                csv_path=None, signal_rows=signal_rows,
            )
        )
        write_table(out / "summary.csv", rows)
        write_signals_summary(out / "signals_summary.csv", signal_rows, finalize=False)

    for i, fname in enumerate(selected, 1):
        print(f"[{i}/{len(selected)}] {fname}", flush=True)
        d_spec, classes, expected = SPECS[fname]
        rows.extend(
            run_one_stream(
                Path(fname).stem,
                d_spec,
                classes,
                expected,
                out,
                cfg,
                args,
                csv_path=args.data_dir / fname,
                signal_rows=signal_rows,
            )
        )
        write_table(out / "summary.csv", rows)
        write_signals_summary(out / "signals_summary.csv", signal_rows, finalize=False)

    write_signals_summary(out / "signals_summary.csv", signal_rows, finalize=True)

    from audit_predictions import audit
    audit(out)
    export_workbook_safe(out)

    (out / "DONE.txt").write_text(
        f"{len(rows)} audited runs. See status and sample counts in summary.csv and signals_summary.csv.\n",
        encoding="utf-8",
    )
    print("DONE:", out, flush=True)
    return out


if __name__ == "__main__":
    main()
