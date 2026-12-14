"""Unit tests for players.py."""

import numpy as np
import pytest

from engine import PLAYER_1, PLAYER_2, drop, legal_moves, new_board, play_game
from players import (
    alphabeta,
    evaluate,
    evaluate_board,
    heuristic_player,
    make_minimax_player,
    make_random_player,
    mcts_player,
    minimax,
    random_player,
    win_block_player,
)


def test_random_players_return_legal_moves() -> None:
    """random_player and make_random_player always return a legal column."""
    b = new_board()
    seeded = make_random_player(seed=123)
    for _ in range(10):
        assert random_player(b, PLAYER_1) in legal_moves(b)
        assert seeded(b, PLAYER_2) in legal_moves(b)


def test_win_block_player_takes_immediate_win() -> None:
    """win_block_player completes 4-in-a-row when available."""
    b = new_board()
    for c in range(3):
        b, _ = drop(b, c, PLAYER_1)
    assert win_block_player(b, PLAYER_1) == 3


def test_win_block_player_blocks_opponent_win() -> None:
    """win_block_player blocks opponent's immediate 4-in-a-row."""
    b = new_board()
    for _ in range(3):
        b, _ = drop(b, 5, PLAYER_2)
    assert win_block_player(b, PLAYER_1) == 5


def test_evaluate_board_prefers_center_and_threats() -> None:
    """evaluate_board gives higher score when player holds center and threats."""
    b = new_board()
    b, _ = drop(b, 3, PLAYER_1)
    b, _ = drop(b, 3, PLAYER_1)
    assert evaluate_board(b, PLAYER_1) > 0
    assert evaluate_board(b, PLAYER_2) < 0


def test_minimax_player_validation_and_tactics() -> None:
    """make_minimax_player validates depth, wins immediately, and blocks threats."""
    with pytest.raises(ValueError):
        make_minimax_player(0)

    ai = make_minimax_player(depth=2)
    b = new_board()
    for c in range(3):
        b, _ = drop(b, c, PLAYER_1)
    assert ai(b, PLAYER_1) == 3

    b_block = new_board()
    for _ in range(3):
        b_block, _ = drop(b_block, 2, PLAYER_2)
    assert ai(b_block, PLAYER_1) == 2


def test_minimax_beats_random() -> None:
    """Minimax-2 defeats a seeded random player over a short series."""
    ai = make_minimax_player(depth=2)
    rnd = make_random_player(seed=7)
    wins = 0
    for i in range(4):
        if i % 2 == 0:
            winner, _, _ = play_game(ai, rnd)
            if winner == PLAYER_1:
                wins += 1
        else:
            winner, _, _ = play_game(rnd, ai)
            if winner == PLAYER_2:
                wins += 1
    assert wins >= 3


def test_heuristic_player_takes_winning_move() -> None:
    """heuristic_player takes an immediate winning move."""
    b = new_board()
    for c in range(3):
        b, _ = drop(b, c, PLAYER_1)
    assert heuristic_player(b, PLAYER_1) == 3


def test_heuristic_player_blocks_loss() -> None:
    """heuristic_player blocks an opponent's immediate winning move."""
    b = new_board()
    for _ in range(3):
        b, _ = drop(b, 4, PLAYER_2)
    assert heuristic_player(b, PLAYER_1) == 4


def test_evaluate_symmetric_for_mirrored_board() -> None:
    """evaluate returns the same score when the board is mirrored left-to-right."""
    b = new_board()
    b, _ = drop(b, 0, PLAYER_1)
    b, _ = drop(b, 1, PLAYER_1)
    b, _ = drop(b, 2, PLAYER_2)
    b, _ = drop(b, 3, PLAYER_1)
    b, _ = drop(b, 5, PLAYER_2)

    mirrored = np.fliplr(b)
    assert evaluate(b, PLAYER_1) == evaluate(mirrored, PLAYER_1)
    assert evaluate(b, PLAYER_2) == evaluate(mirrored, PLAYER_2)


def _random_position(seed: int, plies: int) -> np.ndarray:
    """Generate a legal non-terminal board after up to plies random moves."""
    rnd = make_random_player(seed=seed)
    b = new_board()
    current = PLAYER_1
    for _ in range(plies):
        moves = legal_moves(b)
        if not moves:
            break
        col = rnd(b, current)
        b, _ = drop(b, col, current)
        current = PLAYER_2 if current == PLAYER_1 else PLAYER_1
    return b


def test_alphabeta_matches_minimax_and_visits_fewer_nodes() -> None:
    """alphabeta returns the same score as minimax on 30 positions and visits fewer nodes."""
    total_mm_nodes = 0
    total_ab_nodes = 0

    for i in range(30):
        board = _random_position(seed=100 + i, plies=(i % 8) + 4)
        mm_count = [0]
        ab_count = [0]

        _, mm_score = minimax(board, depth=3, player=PLAYER_1, counter=mm_count)
        _, ab_score = alphabeta(board, depth=3, player=PLAYER_1, counter=ab_count)

        assert ab_score == mm_score
        assert ab_count[0] <= mm_count[0]
        total_mm_nodes += mm_count[0]
        total_ab_nodes += ab_count[0]

    assert total_ab_nodes < total_mm_nodes


def test_mcts_takes_immediate_win() -> None:
    """mcts_player takes an immediate winning move."""
    ai = mcts_player(200)
    b = new_board()
    for c in range(3):
        b, _ = drop(b, c, PLAYER_1)
    assert ai(b, PLAYER_1) == 3


def test_mcts_blocks_immediate_loss_1000_sims() -> None:
    """mcts_player(1000) blocks an opponent's immediate winning move."""
    ai = mcts_player(1000)
    b = new_board()
    for _ in range(3):
        b, _ = drop(b, 5, PLAYER_2)
    assert ai(b, PLAYER_1) == 5


def test_mcts_beats_random_45_of_50() -> None:
    """mcts_player beats random_player in at least 45 of 50 games."""
    ai = mcts_player(200)
    rnd = make_random_player(seed=42)
    wins = 0
    for i in range(50):
        if i % 2 == 0:
            winner, _, _ = play_game(ai, rnd)
            if winner == PLAYER_1:
                wins += 1
        else:
            winner, _, _ = play_game(rnd, ai)
            if winner == PLAYER_2:
                wins += 1
    assert wins >= 45


def test_mcts_1000_beats_100_over_40_games() -> None:
    """mcts_player(1000) scores more wins than mcts_player(100) over 40 games."""
    strong = mcts_player(1000)
    weak = mcts_player(100)
    strong_wins = 0
    weak_wins = 0
    for i in range(40):
        if i % 2 == 0:
            winner, _, _ = play_game(strong, weak)
            if winner == PLAYER_1:
                strong_wins += 1
            elif winner == PLAYER_2:
                weak_wins += 1
        else:
            winner, _, _ = play_game(weak, strong)
            if winner == PLAYER_2:
                strong_wins += 1
            elif winner == PLAYER_1:
                weak_wins += 1
    assert strong_wins > weak_wins
