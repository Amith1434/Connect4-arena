"""Multiprocessing training data generator for Connect-4 neural networks."""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from engine import (
    PLAYER_1,
    PLAYER_2,
    check_win_at,
    drop,
    is_full,
    legal_moves,
    new_board,
    other_player,
)
from players import make_minimax_player, mcts_player

DEFAULT_OUT = Path("data") / "connect4_dataset.npz"


def _make_matchup_players(matchup_id: int, teachers: str = "mixed"):
    """Return (p1_fn, p2_fn) for a given matchup index and teacher set."""
    if teachers == "fast":
        kind = matchup_id % 3
        if kind == 0:
            return make_minimax_player(depth=3), make_minimax_player(depth=3)
        if kind == 1:
            return make_minimax_player(depth=3), mcts_player(n_sims=300)
        return mcts_player(n_sims=300), make_minimax_player(depth=3)

    if teachers == "ab":
        kind = matchup_id % 3
        if kind == 0:
            return make_minimax_player(depth=5), make_minimax_player(depth=5)
        if kind == 1:
            return make_minimax_player(depth=5), make_minimax_player(depth=4)
        return make_minimax_player(depth=4), make_minimax_player(depth=5)

    kind = matchup_id % 3
    if kind == 0:
        return make_minimax_player(depth=5), make_minimax_player(depth=5)
    if kind == 1:
        return make_minimax_player(depth=5), mcts_player(n_sims=1000)
    return mcts_player(n_sims=1000), make_minimax_player(depth=5)


def _simulate_single_game(args: tuple[int, int, str]) -> tuple[list[np.ndarray], list[int], list[int], int]:
    """Play one self-contained game with a fixed seed and return trajectory."""
    game_idx, seed, teachers = args
    rng = random.Random(seed)
    random.seed(seed)

    p1_fn, p2_fn = _make_matchup_players(game_idx, teachers=teachers)
    players = {PLAYER_1: p1_fn, PLAYER_2: p2_fn}

    board = new_board()
    current = PLAYER_1
    random_openings = rng.randint(1, 5)

    boards: list[np.ndarray] = []
    movers: list[int] = []
    chosen_cols: list[int] = []
    winner = 0
    ply = 0

    while True:
        legal = legal_moves(board)
        if not legal:
            winner = 0
            break

        if ply < random_openings:
            col = rng.choice(legal)
        else:
            col = players[current](board.copy(), current)
            boards.append(board.copy())
            movers.append(current)
            chosen_cols.append(col)

        board, row = drop(board, col, current)
        ply += 1

        if check_win_at(board, row, col, current):
            winner = current
            break
        if is_full(board):
            winner = 0
            break

        current = other_player(current)

    return boards, movers, chosen_cols, winner


def generate_dataset(
    num_games: int,
    seed: int = 42,
    workers: int | None = None,
    teachers: str = "mixed",
) -> dict[str, np.ndarray]:
    """Generate a reproducible Connect-4 dataset using multiprocessing."""
    if num_games < 1:
        raise ValueError("num_games must be at least 1.")

    n_workers = workers or max(1, (os.cpu_count() or 2) - 1)
    tasks = [(i, seed + i, teachers) for i in range(num_games)]

    all_boards: list[np.ndarray] = []
    all_players: list[int] = []
    all_moves: list[int] = []
    all_values: list[float] = []

    if n_workers == 1 or num_games < 4:
        results = [_simulate_single_game(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_simulate_single_game, tasks))

    for boards, movers, cols, winner in results:
        for b, mover, col in zip(boards, movers, cols):
            all_boards.append(b)
            all_players.append(mover)
            all_moves.append(col)
            if winner == 0:
                all_values.append(0.0)
            elif winner == mover:
                all_values.append(1.0)
            else:
                all_values.append(-1.0)

    return {
        "boards": np.asarray(all_boards, dtype=np.int8),
        "players": np.asarray(all_players, dtype=np.int8),
        "moves": np.asarray(all_moves, dtype=np.int8),
        "values": np.asarray(all_values, dtype=np.float32),
    }


def save_dataset(dataset: dict[str, np.ndarray], path: Path) -> None:
    """Save generated dataset arrays to a compressed .npz file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dataset)


def benchmark_rate(
    sample_games: int = 8, seed: int = 42, workers: int | None = None, teachers: str = "mixed"
) -> float:
    """Measure throughput (games/sec) on a small sample using multiprocessing."""
    t0 = time.perf_counter()
    generate_dataset(sample_games, seed=seed, workers=workers, teachers=teachers)
    elapsed = max(1e-6, time.perf_counter() - t0)
    return sample_games / elapsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset generation."""
    parser = argparse.ArgumentParser(description="Generate Connect-4 training data.")
    parser.add_argument("--games", type=int, default=120, help="Number of games to simulate.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--workers", type=int, default=None, help="Worker process count.")
    parser.add_argument(
        "--teachers",
        choices=["mixed", "ab", "fast"],
        default="mixed",
        help="Teacher pairing mode: 'mixed' (ab-d5 + mcts-1000), 'ab' (ab-d4/d5), or 'fast' (ab-d3 + mcts-300).",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output .npz path.")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a quick 8-game benchmark and print time estimates without saving.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for benchmarking or generating the Connect-4 dataset."""
    args = parse_args(argv)
    n_workers = args.workers or max(1, (os.cpu_count() or 2) - 1)

    if args.benchmark:
        rate = benchmark_rate(sample_games=8, seed=args.seed, workers=n_workers, teachers=args.teachers)
        est_for_games = args.games / rate
        max_15m = int(rate * 900)
        print(
            f"Benchmark ({n_workers} workers, teachers={args.teachers}): {rate:.2f} games/sec | "
            f"Est. for {args.games} games: {est_for_games:.1f}s | "
            f"Max in ~15 min: ~{max_15m} games"
        )
        return

    t0 = time.perf_counter()
    dataset = generate_dataset(args.games, seed=args.seed, workers=n_workers, teachers=args.teachers)
    save_dataset(dataset, args.out)
    elapsed = time.perf_counter() - t0
    print(
        f"Generated {len(dataset['moves'])} positions from {args.games} games "
        f"in {elapsed:.1f}s -> {args.out}"
    )


if __name__ == "__main__":
    main()
