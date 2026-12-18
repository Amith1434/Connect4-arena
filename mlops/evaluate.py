"""Evaluate trained Connect4Net against baseline bots and log to MLflow."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

from mlops.nn_player import nn_player
from players import heuristic_player, make_minimax_player, mcts_player, random_player
from tournament import run_match, wilson_ci

DEFAULT_MODEL = Path("models") / "connect4_net.pt"
DEFAULT_OUT = Path("results") / "nn_eval.json"
DEFAULT_MLRUNS = Path("mlruns")


def baseline_opponents() -> dict[str, object]:
    """Return the four benchmark opponents."""
    return {
        "random": random_player,
        "heuristic": heuristic_player,
        "ab-d5": make_minimax_player(depth=5),
        "mcts-1000": mcts_player(n_sims=1000),
    }


def evaluate_nn(
    model_path: Path = DEFAULT_MODEL,
    modes: list[str] | None = None,
    games: int = 20,
    depth: int = 3,
    threshold: float = 0.5,
    seed: int = 42,
    out_path: Path = DEFAULT_OUT,
    log_mlflow: bool = True,
) -> tuple[dict, bool]:
    """Evaluate NN modes against all 4 bots, save JSON, and return (report, passed)."""
    eval_modes = modes or ["policy", "hybrid"]
    opponents = baseline_opponents()
    rng = random.Random(seed)

    report: dict[str, object] = {
        "model_path": str(model_path),
        "games_per_opponent": games,
        "threshold": threshold,
        "modes": {},
    }

    for mode in eval_modes:
        agent = nn_player(model_path, mode=mode, depth=depth)
        mode_results: dict[str, dict[str, float | int]] = {}
        for opp_name, opp_fn in opponents.items():
            res = run_match(
                agent,
                opp_fn,  # type: ignore[arg-type]
                games=games,
                random_opening_moves=2,
                rng=rng,
            )
            wins = int(res["p1_wins"])
            losses = int(res["p2_wins"])
            draws = int(res["draws"])
            points = wins + 0.5 * draws
            rate, ci_low, ci_high = wilson_ci(points, games)
            mode_results[opp_name] = {
                "games": games,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "win_rate": round(rate, 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "avg_moves": float(res["avg_moves"]),
            }
        report["modes"][mode] = mode_results  # type: ignore[index]

    primary_mode = "hybrid" if "hybrid" in eval_modes else eval_modes[0]
    primary_results = report["modes"][primary_mode]  # type: ignore[index]
    passed = all(
        float(stats["win_rate"]) >= threshold for stats in primary_results.values()
    )
    report["primary_mode"] = primary_mode
    report["passed_threshold"] = passed

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if log_mlflow:
        mlflow.set_tracking_uri(DEFAULT_MLRUNS.resolve().as_uri())
        mlflow.set_experiment("connect4-nn")
        with mlflow.start_run(run_name=f"eval_{primary_mode}"):
            mlflow.log_params({"games": games, "depth": depth, "threshold": threshold})
            for mode, mres in report["modes"].items():  # type: ignore[union-attr]
                for opp_name, stats in mres.items():
                    mlflow.log_metric(f"{mode}_vs_{opp_name}_winrate", stats["win_rate"])
            mlflow.log_artifact(str(out_path))

    return report, passed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for NN evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Connect4Net against arena bots.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Model .pt path.")
    parser.add_argument(
        "--mode",
        choices=["policy", "hybrid", "both"],
        default="both",
        help="NN inference mode(s) to evaluate.",
    )
    parser.add_argument("--games", type=int, default=20, help="Games per opponent.")
    parser.add_argument("--depth", type=int, default=3, help="Hybrid search depth.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Minimum required win rate against every opponent (0..1).",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON path.")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for NN evaluation; returns 0 if threshold met, else 1."""
    args = parse_args(argv)
    modes = ["policy", "hybrid"] if args.mode == "both" else [args.mode]
    report, passed = evaluate_nn(
        model_path=args.model,
        modes=modes,
        games=args.games,
        depth=args.depth,
        threshold=args.threshold,
        out_path=args.out,
        log_mlflow=not args.no_mlflow,
    )

    for mode, mres in report["modes"].items():  # type: ignore[union-attr]
        print(f"\n=== Mode: {mode} ===")
        for opp, s in mres.items():
            print(
                f"  vs {opp:<10}: {s['wins']}W-{s['draws']}D-{s['losses']}L | "
                f"win_rate={s['win_rate']*100:.1f}% "
                f"[{s['ci_low']*100:.1f}%, {s['ci_high']*100:.1f}%]"
            )

    print(f"\nSaved evaluation report to {args.out}")
    print(f"Primary mode ({report['primary_mode']}) passed threshold {args.threshold}: {passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
