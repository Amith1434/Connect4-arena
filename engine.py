"""Core Connect-4 game engine."""

from __future__ import annotations

from typing import Callable

import numpy as np

ROWS = 6
COLS = 7
EMPTY = 0
PLAYER_1 = 1
PLAYER_2 = 2
CONNECT_N = 4

PlayerFn = Callable[[np.ndarray, int], int]


def new_board() -> np.ndarray:
    """Return an empty 6x7 Connect-4 board of int8 zeros."""
    return np.zeros((ROWS, COLS), dtype=np.int8)


def legal_moves(board: np.ndarray) -> list[int]:
    """Return a list of column indices (0..6) that are not full."""
    return [c for c in range(COLS) if board[0, c] == EMPTY]


def drop(board: np.ndarray, col: int, player: int) -> tuple[np.ndarray, int]:
    """Drop a piece for player into col on a copy of board, returning (new_board, row)."""
    if not 0 <= col < COLS:
        raise ValueError(f"Column {col} out of range 0..{COLS - 1}.")
    if player not in (PLAYER_1, PLAYER_2):
        raise ValueError(f"Invalid player {player}; expected 1 or 2.")
    if board[0, col] != EMPTY:
        raise ValueError(f"Column {col} is full.")

    next_board = board.copy()
    for r in range(ROWS - 1, -1, -1):
        if next_board[r, col] == EMPTY:
            next_board[r, col] = player
            return next_board, r

    raise ValueError(f"Column {col} is full.")


def _count_in_direction(
    board: np.ndarray, r: int, c: int, dr: int, dc: int, player: int
) -> int:
    """Count consecutive pieces belonging to player starting one step from (r, c)."""
    count = 0
    nr, nc = r + dr, c + dc
    while 0 <= nr < ROWS and 0 <= nc < COLS and board[nr, nc] == player:
        count += 1
        nr += dr
        nc += dc
    return count


def check_win_at(board: np.ndarray, r: int, c: int, player: int) -> bool:
    """Return True if (r, c) completes 4-in-a-row for player."""
    if not (0 <= r < ROWS and 0 <= c < COLS):
        return False
    if board[r, c] != player:
        return False

    directions = ((0, 1), (1, 0), (1, 1), (-1, 1))
    for dr, dc in directions:
        total = (
            1
            + _count_in_direction(board, r, c, dr, dc, player)
            + _count_in_direction(board, r, c, -dr, -dc, player)
        )
        if total >= CONNECT_N:
            return True
    return False


def is_full(board: np.ndarray) -> bool:
    """Return True when the board is full (no legal moves remain)."""
    return len(legal_moves(board)) == 0


def is_draw(board: np.ndarray) -> bool:
    """Return True when no legal moves remain."""
    return is_full(board)


def other_player(player: int) -> int:
    """Return the opponent's player number (1 <-> 2)."""
    if player == PLAYER_1:
        return PLAYER_2
    if player == PLAYER_2:
        return PLAYER_1
    raise ValueError(f"Invalid player {player}; expected 1 or 2.")


def play_game(p1: PlayerFn, p2: PlayerFn) -> tuple[int, np.ndarray, int]:
    """Play a full game between p1 and p2, returning (winner, final_board, moves)."""
    board = new_board()
    players = {PLAYER_1: p1, PLAYER_2: p2}
    current = PLAYER_1
    moves = 0

    while True:
        legal = legal_moves(board)
        if not legal:
            return 0, board, moves

        col = players[current](board.copy(), current)
        if col not in legal:
            raise ValueError(f"Player {current} chose illegal column {col}.")

        board, row = drop(board, col, current)
        moves += 1

        if check_win_at(board, row, col, current):
            return current, board, moves

        current = other_player(current)


def format_board(board: np.ndarray) -> str:
    """Return a human-readable ASCII representation of the board."""
    symbols = {EMPTY: ".", PLAYER_1: "X", PLAYER_2: "O"}
    lines = [" ".join(symbols[int(board[r, c])] for c in range(COLS)) for r in range(ROWS)]
    lines.append(" ".join(str(c) for c in range(COLS)))
    return "\n".join(lines)
