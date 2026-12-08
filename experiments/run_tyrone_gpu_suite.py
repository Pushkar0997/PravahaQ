"""
PravahaQ — Tyrone 4x Tesla T4 & 96-Core Xeon Benchmark Suite CLI
================================================================
Resume-safe CLI wired to `configs/paper_ablation_matrix.yaml`.

Modes:
  - `smoke`:       <15s local CPU verification (1 seed, small N/chi, tiny QEM sweep)
  - `gpu-scaling`: Tesla T4 vs CPU scaling for MPSSimulator (N=8..24, chi=8..128)
                   and BFDCQOEngine (N=8..18)
  - `ablation`:    Full 5-seed multi-scale ablation using bounded ProcessPoolExecutor
  - `noise-qem`:   Hardware-calibrated noise x CVaR x ZNE sweep
  - `all`:         Runs gpu-scaling + ablation + noise-qem sequentially

Outputs (in `--output-dir`):
  - `runs.jsonl`:        Immediate per-run checkpoint log keyed by `run_key`
  - `summary.json`:      Aggregated results + full hardware/git/version provenance
  - `tyrone_tables.tex`: Publication-ready booktabs LaTeX tables
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "paper_ablation_matrix.yaml"


def _parse_int_csv(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return tuple(int(p) for p in parts) if parts else None


def _parse_str_csv(raw: str | None) -> tuple[str, ...] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return tuple(parts) if parts else None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PravahaQ resume-safe Tyrone GPU / 96-core ablation & QEM suite."
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "gpu-scaling", "dense-mps", "ablation", "noise-qem", "all"),
        default="smoke",
        help="Benchmark suite mode (default: smoke).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy", "cupy"),
        default="auto",
        help="Array backend for MPSSimulator & BFDCQOEngine (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        choices=("complex128", "complex64"),
        default="complex128",
        help="Complex precision for tensor/statevector evolution (default: complex128).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA GPU device index for telemetry/dispatch (default: 0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Bounded worker processes for multi-seed ablation (default: 4).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to paper_ablation_matrix.yaml.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Optional comma-separated seed override (e.g. 42,108).",
    )
    parser.add_argument(
        "--scales",
        type=str,
        default=None,
        help="Optional comma-separated problem scale label override.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "experiments" / "results" / "tyrone_runs",
        help="Output directory for runs.jsonl, summary.json, and tyrone_tables.tex.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed run_key entries present in runs.jsonl.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    src_dir = str(ROOT_DIR / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from pravaha_q.benchmarks.gpu_scaling_harness import (
        SuiteRunConfig,
        run_tyrone_suite,
    )

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = SuiteRunConfig(
        mode=args.mode,
        backend=args.backend,
        dtype=args.dtype,
        device=args.device,
        workers=max(1, int(args.workers)),
        output_dir=args.output_dir,
        config_path=args.config,
        resume=bool(args.resume),
        seeds_override=_parse_int_csv(args.seeds),
        scales_override=_parse_str_csv(args.scales),
    )

    payload = run_tyrone_suite(cfg)
    stats = payload["execution_stats"]
    prov = payload["provenance"]

    print(
        f"[+] PravahaQ Tyrone Suite ({cfg.mode}) completed in "
        f"{stats['suite_wall_clock_s']:.3f}s "
        f"(new={stats['newly_executed_runs']}, "
        f"skipped={stats['skipped_resumed_runs']}, "
        f"total={stats['total_checkpointed_runs']})"
    )
    print(
        f"    Provenance : git={prov['git_commit']} ({prov['git_branch']}) | "
        f"gpu={prov['gpu_model']} | backend={cfg.backend} | dtype={cfg.dtype}"
    )
    print(f"    Artifacts  : {cfg.output_dir / 'runs.jsonl'}")
    print(f"                 {cfg.output_dir / 'summary.json'}")
    print(f"                 {cfg.output_dir / 'tyrone_tables.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
