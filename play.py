"""Interactive CLI to play Connect-4 against a chosen AI opponent and difficulty."""

from __future__ import annotations

import numpy as np

from engine import (
    PLAYER_1,
    PLAYER_2,
    PlayerFn,
    check_win_at,
    drop,
    format_board,
    is_full,
    legal_moves,
    new_board,
    other_player,
)
from players import (
    heuristic_player,
    make_minimax_player,
    mcts_player,
    random_player,
)


def human_player(board: np.ndarray, player: int) -> int:
    """Prompt a human player to choose a legal column on the CLI."""
    symbol = "X" if player == PLAYER_1 else "O"
    legal = legal_moves(board)
    print(f"Player {player} ({symbol}) legal columns: {legal}")

    while True:
        raw = input("Choose column (0-6): ").strip()
        if not raw.isdigit():
            print("Please enter a number from 0 to 6.")
            continue
        col = int(raw)
        if col not in legal:
            print(f"Column {col} is not legal. Choose from {legal}.")
            continue
        return col


def _choose_difficulty(
    label: str, presets: dict[str, tuple[str, int]]
) -> tuple[str, int]:
    """Prompt the user to pick a difficulty preset for a parameterized AI."""
    print(f"\nChoose {label} difficulty:")
    for key, (desc, _) in presets.items():
        print(f"  {key}. {desc}")

    while True:
        choice = input("Select difficulty (default 2): ").strip() or "2"
        if choice in presets:
            return presets[choice]
        print(f"Invalid selection. Choose from {', '.join(presets.keys())}.")


def choose_opponent() -> tuple[str, PlayerFn]:
    """Prompt the user to select an AI opponent and difficulty level."""
    print("Choose an opponent:")
    print("  1. Random (Easy)")
    print("  2. Heuristic (Medium)")
    print("  3. Alpha-Beta Minimax (Choose depth)")
    print("  4. Monte Carlo Tree Search (Choose simulations)")

    while True:
        choice = input("Select opponent (1-4, default 2): ").strip() or "2"
        if choice == "1":
            return "Random", random_player
        if choice == "2":
            return "Heuristic", heuristic_player
        if choice == "3":
            desc, depth = _choose_difficulty(
                "Alpha-Beta",
                {
                    "1": ("Easy (depth 2)", 2),
                    "2": ("Medium (depth 3)", 3),
                    "3": ("Hard (depth 5)", 5),
                },
            )
            return f"Alpha-Beta {desc}", make_minimax_player(depth=depth)
        if choice == "4":
            desc, sims = _choose_difficulty(
                "MCTS",
                {
                    "1": ("Easy (100 simulations)", 100),
                    "2": ("Medium (200 simulations)", 200),
                    "3": ("Hard (1000 simulations)", 1000),
                },
            )
            return f"MCTS {desc}", mcts_player(n_sims=sims)
        print("Invalid selection. Enter 1, 2, 3, or 4.")


def main() -> None:
    """Run an interactive human-vs-AI Connect-4 game."""
    print("=== Connect-4 AI Arena ===")
    ai_name, ai_fn = choose_opponent()
    first = input("Play first as X? (Y/n): ").strip().lower()
    human_side = PLAYER_2 if first == "n" else PLAYER_1

    board = new_board()
    current = PLAYER_1

    while True:
        print()
        print(format_board(board))

        if is_full(board):
            print("\nDraw! The board is full.")
            return

        if current == human_side:
            col = human_player(board, current)
        else:
            print(f"{ai_name} is thinking...")
            col = ai_fn(board.copy(), current)
            print(f"{ai_name} drops in column {col}.")

        board, row = drop(board, col, current)

        if check_win_at(board, row, col, current):
            print()
            print(format_board(board))
            if current == human_side:
                print(f"\nYou win against {ai_name}!")
            else:
                print(f"\n{ai_name} wins!")
            return

        current = other_player(current)


if __name__ == "__main__":
    main()
