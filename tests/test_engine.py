"""Unit tests for engine.py."""

import numpy as np
import pytest

from engine import (
    COLS,
    EMPTY,
    PLAYER_1,
    PLAYER_2,
    ROWS,
    check_win_at,
    drop,
    format_board,
    is_draw,
    is_full,
    legal_moves,
    new_board,
    other_player,
    play_game,
)


def test_new_board_shape_and_dtype() -> None:
    """new_board returns a 6x7 int8 array filled with zeros."""
    b = new_board()
    assert b.shape == (ROWS, COLS)
    assert b.dtype == np.int8
    assert np.all(b == EMPTY)


def test_drop_gravity_and_immutability() -> None:
    """drop places pieces from bottom up and never mutates the input board."""
    b0 = new_board()
    b1, r1 = drop(b0, 3, PLAYER_1)
    assert r1 == 5
    assert b1[5, 3] == PLAYER_1
    assert b0[5, 3] == EMPTY

    b2, r2 = drop(b1, 3, PLAYER_2)
    assert r2 == 4
    assert b2[4, 3] == PLAYER_2
    assert b1[4, 3] == EMPTY


def test_drop_validation_and_legal_moves() -> None:
    """legal_moves excludes full columns and drop raises on invalid inputs."""
    b = new_board()
    assert legal_moves(b) == [0, 1, 2, 3, 4, 5, 6]

    for i in range(ROWS):
        b, _ = drop(b, 0, PLAYER_1 if i % 2 == 0 else PLAYER_2)

    assert 0 not in legal_moves(b)
    with pytest.raises(ValueError):
        drop(b, 0, PLAYER_1)
    with pytest.raises(ValueError):
        drop(b, -1, PLAYER_1)
    with pytest.raises(ValueError):
        drop(b, 7, PLAYER_1)
    with pytest.raises(ValueError):
        drop(b, 1, 3)


def test_check_win_at_all_directions() -> None:
    """check_win_at detects horizontal, vertical, and both diagonal wins."""
    # Horizontal
    bh = new_board()
    for c in range(4):
        bh[5, c] = PLAYER_1
    assert check_win_at(bh, 5, 2, PLAYER_1)
    assert not check_win_at(bh, 5, 2, PLAYER_2)

    # Vertical
    bv = new_board()
    for r in range(2, 6):
        bv[r, 4] = PLAYER_2
    assert check_win_at(bv, 2, 4, PLAYER_2)

    # Diagonal down-right
    bd1 = new_board()
    for i in range(4):
        bd1[1 + i, 1 + i] = PLAYER_1
    assert check_win_at(bd1, 3, 3, PLAYER_1)

    # Diagonal up-right
    bd2 = new_board()
    for i in range(4):
        bd2[5 - i, 1 + i] = PLAYER_2
    assert check_win_at(bd2, 2, 4, PLAYER_2)


def test_check_win_at_out_of_bounds_and_short_line() -> None:
    """check_win_at returns False for out-of-bounds coords or 3-in-a-row."""
    b = new_board()
    for c in range(3):
        b[5, c] = PLAYER_1
    assert not check_win_at(b, 5, 1, PLAYER_1)
    assert not check_win_at(b, -1, 0, PLAYER_1)
    assert not check_win_at(b, 6, 0, PLAYER_1)


def test_is_draw_and_other_player() -> None:
    """is_full/is_draw detect full boards and other_player alternates 1 and 2."""
    b = new_board()
    assert not is_full(b)
    assert not is_draw(b)
    b[0, :] = PLAYER_1
    assert is_full(b)
    assert is_draw(b)

    assert other_player(PLAYER_1) == PLAYER_2
    assert other_player(PLAYER_2) == PLAYER_1
    with pytest.raises(ValueError):
        other_player(0)


def test_play_game_winner_and_illegal_move() -> None:
    """play_game resolves a win and rejects illegal moves."""
    def always_col_0(board: np.ndarray, player: int) -> int:
        """Always pick column 0."""
        del board, player
        return 0

    def always_col_1(board: np.ndarray, player: int) -> int:
        """Always pick column 1."""
        del board, player
        return 1

    winner, _, moves = play_game(always_col_0, always_col_1)
    assert winner == PLAYER_1
    assert moves == 7

    def bad_player(board: np.ndarray, player: int) -> int:
        """Return an out-of-range column."""
        del board, player
        return 99

    with pytest.raises(ValueError):
        play_game(bad_player, always_col_1)


def test_format_board_contains_pieces_and_footer() -> None:
    """format_board renders X, O, and column indices."""
    b = new_board()
    b, _ = drop(b, 3, PLAYER_1)
    b, _ = drop(b, 3, PLAYER_2)
    text = format_board(b)
    assert "X" in text
    assert "O" in text
    assert "0 1 2 3 4 5 6" in text
