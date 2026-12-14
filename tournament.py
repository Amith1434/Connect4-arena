"""Round-robin tournament runner, statistics, and plotting for Connect-4 AIs."""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np

from engine import (
    PLAYER_1,
    PLAYER_2,
    PlayerFn,
    check_win_at,
    drop,
    is_full,
    legal_moves,
    new_board,
    other_player,
)
from players import (
    heuristic_player,
    make_minimax_player,
    make_random_player,
    mcts_player,
    random_player,
    win_block_player,
)

RESULTS_DIR = Path(__file__).parent / "results"


def play_game(
    p1: PlayerFn,
    p2: PlayerFn,
    random_opening_moves: int = 0,
    rng: random.Random | None = None,
) -> tuple[int, np.ndarray, int]:
    """Play a game between p1 and p2 with optional random opening plies."""
    board = new_board()
    players = {PLAYER_1: p1, PLAYER_2: p2}
    current = PLAYER_1
    moves = 0
    chooser = rng or random

    while True:
        legal = legal_moves(board)
        if not legal:
            return 0, board, moves

        if moves < random_opening_moves:
            col = chooser.choice(legal)
        else:
            col = players[current](board.copy(), current)
            if col not in legal:
                raise ValueError(f"Player {current} chose illegal column {col}.")

        board, row = drop(board, col, current)
        moves += 1

        if check_win_at(board, row, col, current):
            return current, board, moves
        if is_full(board):
            return 0, board, moves

        current = other_player(current)


def default_players() -> dict[str, PlayerFn]:
    """Return the standard arena lineup of six Connect-4 AI players."""
    return {
        "random": random_player,
        "heuristic": heuristic_player,
        "ab-d3": make_minimax_player(depth=3),
        "ab-d5": make_minimax_player(depth=5),
        "mcts-200": mcts_player(200),
        "mcts-1000": mcts_player(1000),
    }


def run_match(
    p1: PlayerFn,
    p2: PlayerFn,
    games: int = 10,
    random_opening_moves: int = 0,
    rng: random.Random | None = None,
) -> dict[str, int | float]:
    """Play a balanced match between p1 and p2, alternating who moves first."""
    if games < 1:
        raise ValueError("games must be at least 1.")

    p1_wins = 0
    p2_wins = 0
    draws = 0
    total_moves = 0

    for i in range(games):
        if i % 2 == 0:
            winner, _, moves = play_game(
                p1, p2, random_opening_moves=random_opening_moves, rng=rng
            )
            if winner == PLAYER_1:
                p1_wins += 1
            elif winner == PLAYER_2:
                p2_wins += 1
            else:
                draws += 1
        else:
            winner, _, moves = play_game(
                p2, p1, random_opening_moves=random_opening_moves, rng=rng
            )
            if winner == PLAYER_1:
                p2_wins += 1
            elif winner == PLAYER_2:
                p1_wins += 1
            else:
                draws += 1
        total_moves += moves

    return {
        "p1_wins": p1_wins,
        "p2_wins": p2_wins,
        "draws": draws,
        "avg_moves": round(total_moves / games, 2),
    }


def run_round_robin(
    players: dict[str, PlayerFn],
    games_per_pair: int = 20,
    random_opening_moves: int = 2,
    seed: int | None = 42,
) -> list[dict[str, str | int]]:
    """Run a round-robin tournament and return per-game records."""
    if games_per_pair < 1:
        raise ValueError("games_per_pair must be at least 1.")

    rng = random.Random(seed)
    names = list(players.keys())
    records: list[dict[str, str | int]] = []
    game_id = 1

    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            for g in range(games_per_pair):
                if g % 2 == 0:
                    p1_name, p2_name = name_a, name_b
                else:
                    p1_name, p2_name = name_b, name_a

                winner_side, _, moves = play_game(
                    players[p1_name],
                    players[p2_name],
                    random_opening_moves=random_opening_moves,
                    rng=rng,
                )
                if winner_side == PLAYER_1:
                    winner_name = p1_name
                elif winner_side == PLAYER_2:
                    winner_name = p2_name
                else:
                    winner_name = "draw"

                records.append(
                    {
                        "game_id": game_id,
                        "p1": p1_name,
                        "p2": p2_name,
                        "winner_side": winner_side,
                        "winner_name": winner_name,
                        "moves": moves,
                    }
                )
                game_id += 1

    return records


def wilson_ci(wins: float, total: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return (rate, lower_bound, upper_bound) in [0, 1] using Wilson 95% CI."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = max(0.0, min(1.0, wins / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def compute_elo(
    games: list[dict[str, str | int]],
    names: list[str],
    initial: float = 1500.0,
    k: float = 24.0,
) -> dict[str, float]:
    """Compute Elo ratings from a sequence of game records."""
    ratings = {name: initial for name in names}
    for g in games:
        p1 = str(g["p1"])
        p2 = str(g["p2"])
        winner_side = int(g["winner_side"])

        r1, r2 = ratings[p1], ratings[p2]
        exp1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        exp2 = 1.0 - exp1

        if winner_side == PLAYER_1:
            s1, s2 = 1.0, 0.0
        elif winner_side == PLAYER_2:
            s1, s2 = 0.0, 1.0
        else:
            s1, s2 = 0.5, 0.5

        ratings[p1] = r1 + k * (s1 - exp1)
        ratings[p2] = r2 + k * (s2 - exp2)
    return ratings


def summarize_standings(
    games: list[dict[str, str | int]], names: list[str]
) -> list[dict[str, str | int | float]]:
    """Aggregate wins, draws, losses, Wilson 95% CIs, and Elo ratings."""
    stats: dict[str, dict[str, int]] = {
        name: {"wins": 0, "draws": 0, "losses": 0, "games": 0} for name in names
    }
    for g in games:
        p1 = str(g["p1"])
        p2 = str(g["p2"])
        winner_side = int(g["winner_side"])
        stats[p1]["games"] += 1
        stats[p2]["games"] += 1
        if winner_side == PLAYER_1:
            stats[p1]["wins"] += 1
            stats[p2]["losses"] += 1
        elif winner_side == PLAYER_2:
            stats[p2]["wins"] += 1
            stats[p1]["losses"] += 1
        else:
            stats[p1]["draws"] += 1
            stats[p2]["draws"] += 1

    elos = compute_elo(games, names)
    standings: list[dict[str, str | int | float]] = []
    for name in names:
        s = stats[name]
        total = s["games"]
        points = s["wins"] + 0.5 * s["draws"]
        rate, low, high = wilson_ci(points, total)
        standings.append(
            {
                "player": name,
                "games": total,
                "wins": s["wins"],
                "draws": s["draws"],
                "losses": s["losses"],
                "points": points,
                "win_rate_pct": round(rate * 100.0, 1),
                "ci_low_pct": round(low * 100.0, 1),
                "ci_high_pct": round(high * 100.0, 1),
                "elo": round(elos[name], 1),
            }
        )

    standings.sort(key=lambda row: float(row["elo"]), reverse=True)
    return standings


def pairwise_win_rates(
    games: list[dict[str, str | int]], names: list[str]
) -> np.ndarray:
    """Return an NxN matrix of score percentages (row player vs col player)."""
    idx = {name: i for i, name in enumerate(names)}
    n = len(names)
    points = np.zeros((n, n), dtype=float)
    counts = np.zeros((n, n), dtype=int)

    for g in games:
        i = idx[str(g["p1"])]
        j = idx[str(g["p2"])]
        winner_side = int(g["winner_side"])
        counts[i, j] += 1
        counts[j, i] += 1
        if winner_side == PLAYER_1:
            points[i, j] += 1.0
        elif winner_side == PLAYER_2:
            points[j, i] += 1.0
        else:
            points[i, j] += 0.5
            points[j, i] += 0.5

    matrix = np.full((n, n), np.nan, dtype=float)
    mask = counts > 0
    matrix[mask] = (points[mask] / counts[mask]) * 100.0
    return matrix


def run_tournament(
    players: dict[str, PlayerFn], games_per_pair: int = 10
) -> list[dict[str, str | int | float]]:
    """Run a round-robin tournament and return sorted standings rows."""
    games = run_round_robin(players, games_per_pair=games_per_pair, random_opening_moves=0)
    return summarize_standings(games, list(players.keys()))


def format_standings(standings: list[dict[str, str | int | float]]) -> str:
    """Format tournament standings with Wilson 95% CI and Elo ratings."""
    header = (
        f"{'Player':<12} {'G':>4} {'W':>4} {'D':>4} {'L':>4} "
        f"{'Win%':>6} {'95% CI':>15} {'Elo':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for row in standings:
        ci_low = float(row.get("ci_low_pct", 0.0))
        ci_high = float(row.get("ci_high_pct", 0.0))
        elo = float(row.get("elo", 1500.0))
        lines.append(
            f"{str(row['player']):<12} "
            f"{int(row['games']):>4} "
            f"{int(row['wins']):>4} "
            f"{int(row['draws']):>4} "
            f"{int(row['losses']):>4} "
            f"{float(row['win_rate_pct']):>6.1f} "
            f"[{ci_low:>5.1f}, {ci_high:>5.1f}] "
            f"{elo:>7.1f}"
        )
    return "\n".join(lines)


def save_games_csv(games: list[dict[str, str | int]], path: Path) -> None:
    """Write per-game tournament records to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["game_id", "p1", "p2", "winner_side", "winner_name", "moves"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(games)


def save_results_csv(
    standings: list[dict[str, str | int | float]], path: Path
) -> None:
    """Write tournament standings to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "player",
        "games",
        "wins",
        "draws",
        "losses",
        "points",
        "win_rate_pct",
        "ci_low_pct",
        "ci_high_pct",
        "elo",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(standings)


def plot_standings(
    standings: list[dict[str, str | int | float]], path: Path
) -> bool:
    """Plot Elo ratings bar chart with matplotlib if installed."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    names = [str(row["player"]) for row in standings]
    elos = [float(row.get("elo", 1500.0)) for row in standings]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(names, elos, color="#2b6cb0")
    ax.axhline(1500, color="#718096", linestyle="--", linewidth=1)
    ax.set_ylabel("Elo Rating")
    ax.set_title("Connect-4 AI Arena Elo Ratings")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_winrate_heatmap(
    matrix: np.ndarray, names: list[str], path: Path
) -> bool:
    """Plot pairwise win-rate heatmap PNG if matplotlib is installed."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticklabels(names)
    ax.set_title("Pairwise Score Rate (%) — Row vs Column")
    fig.colorbar(im, ax=ax, label="Score Rate (%)")

    for i in range(len(names)):
        for j in range(len(names)):
            val = matrix[i, j]
            text = "-" if np.isnan(val) else f"{val:.0f}%"
            ax.text(j, i, text, ha="center", va="center", color="black", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_strength_curve(
    x_values: list[int],
    y_values: list[float],
    xlabel: str,
    title: str,
    path: Path,
) -> bool:
    """Plot a strength-versus-parameter line chart if matplotlib is installed."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(x_values, y_values, marker="o", linewidth=2, color="#2f855a")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Elo Rating")
    ax.set_title(title)
    ax.set_xticks(x_values)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def generate_all_plots(
    games: list[dict[str, str | int]],
    standings: list[dict[str, str | int | float]],
    names: list[str],
    results_dir: Path = RESULTS_DIR,
) -> list[Path]:
    """Generate heatmap, Elo bar chart, and strength curves if matplotlib exists."""
    elo_by_name = {str(r["player"]): float(r["elo"]) for r in standings}
    saved: list[Path] = []

    heatmap_path = results_dir / "winrate_heatmap.png"
    if plot_winrate_heatmap(pairwise_win_rates(games, names), names, heatmap_path):
        saved.append(heatmap_path)

    elo_path = results_dir / "elo_ratings.png"
    if plot_standings(standings, elo_path):
        saved.append(elo_path)

    depth_entries = [(3, "ab-d3"), (5, "ab-d5")]
    if all(name in elo_by_name for _, name in depth_entries):
        depth_path = results_dir / "strength_vs_depth.png"
        if plot_strength_curve(
            [d for d, _ in depth_entries],
            [elo_by_name[name] for _, name in depth_entries],
            "Alpha-Beta Search Depth",
            "Strength vs Alpha-Beta Depth",
            depth_path,
        ):
            saved.append(depth_path)

    sim_entries = [(200, "mcts-200"), (1000, "mcts-1000")]
    if all(name in elo_by_name for _, name in sim_entries):
        sim_path = results_dir / "strength_vs_simulations.png"
        if plot_strength_curve(
            [s for s, _ in sim_entries],
            [elo_by_name[name] for _, name in sim_entries],
            "MCTS Simulations per Move",
            "Strength vs MCTS Simulations",
            sim_path,
        ):
            saved.append(sim_path)

    return saved


def estimate_runtime_seconds(
    players: dict[str, PlayerFn], games_per_pair: int, avg_plies_per_side: int = 10
) -> float:
    """Benchmark one move per player and estimate total round-robin runtime."""
    board = new_board()
    per_move: dict[str, float] = {}
    for name, fn in players.items():
        t0 = time.perf_counter()
        fn(board.copy(), PLAYER_1)
        per_move[name] = time.perf_counter() - t0

    names = list(players.keys())
    total_sec = 0.0
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            total_sec += games_per_pair * avg_plies_per_side * (per_move[a] + per_move[b])
    return total_sec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for tournament size and quick mode."""
    parser = argparse.ArgumentParser(description="Connect-4 AI Arena Tournament")
    parser.add_argument("-n", "--n", type=int, default=20, help="Games per pairing.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick tournament with N=10 games per pairing.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for openings.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the Connect-4 AI tournament, save CSVs, and generate PNG charts."""
    args = parse_args(argv)
    n_games = 10 if args.quick else args.n
    players = default_players()
    names = list(players.keys())
    pairings = len(names) * (len(names) - 1) // 2

    est = estimate_runtime_seconds(players, n_games)
    print(
        f"Running {pairings} pairings x {n_games} games ({pairings * n_games} total). "
        f"Estimated runtime: ~{est:.1f}s"
    )

    t0 = time.perf_counter()
    games = run_round_robin(
        players, games_per_pair=n_games, random_opening_moves=2, seed=args.seed
    )
    elapsed = time.perf_counter() - t0
    standings = summarize_standings(games, names)

    print(f"\nCompleted in {elapsed:.1f}s\n")
    print(format_standings(standings))

    games_csv = RESULTS_DIR / "games.csv"
    save_games_csv(games, games_csv)
    print(f"\nSaved {len(games)} games to {games_csv}")

    standings_csv = RESULTS_DIR / "standings.csv"
    save_results_csv(standings, standings_csv)
    print(f"Saved standings to {standings_csv}")

    saved_plots = generate_all_plots(games, standings, names, RESULTS_DIR)
    if saved_plots:
        for p in saved_plots:
            print(f"Saved chart to {p}")
    else:
        print("matplotlib not installed; skipped PNG chart generation.")


if __name__ == "__main__":
    main()
