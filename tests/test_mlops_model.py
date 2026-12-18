"""Tests for mlops/model.py and mlops/nn_player.py."""

import numpy as np
import torch

from engine import PLAYER_1, PLAYER_2, ROWS, drop, legal_moves, new_board
from mlops.model import Connect4Net, encode_board
from mlops.nn_player import nn_player_from_model


def test_encode_board_shape_and_perspective_flip() -> None:
    """encode_board returns (3, 6, 7) and swaps channels 0 and 1 across players."""
    b = new_board()
    b, _ = drop(b, 3, PLAYER_1)
    b, _ = drop(b, 2, PLAYER_2)

    enc1 = encode_board(b, PLAYER_1)
    enc2 = encode_board(b, PLAYER_2)

    assert enc1.shape == (3, 6, 7)
    assert enc1.dtype == np.float32
    assert np.array_equal(enc1[0], enc2[1])
    assert np.array_equal(enc1[1], enc2[0])
    assert np.array_equal(enc1[2], enc2[2])


def test_connect4_net_forward_shapes_and_value_range() -> None:
    """Connect4Net outputs (B, 7) logits and (B, 1) values in [-1, 1]."""
    model = Connect4Net(channels=16)
    x = torch.zeros((4, 3, 6, 7), dtype=torch.float32)
    logits, val = model(x)
    assert logits.shape == (4, 7)
    assert val.shape == (4, 1)
    assert torch.all(val >= -1.0) and torch.all(val <= 1.0)


def test_nn_player_always_returns_legal_column() -> None:
    """Both policy and hybrid modes mask full columns and return legal moves."""
    model = Connect4Net(channels=16)
    model.eval()

    b = new_board()
    for i in range(ROWS):
        b, _ = drop(b, 0, PLAYER_1 if i % 2 == 0 else PLAYER_2)
        b, _ = drop(b, 6, PLAYER_2 if i % 2 == 0 else PLAYER_1)

    legal = set(legal_moves(b))
    assert 0 not in legal and 6 not in legal

    policy_fn = nn_player_from_model(model, mode="policy")
    hybrid_fn = nn_player_from_model(model, mode="hybrid", depth=2)

    assert policy_fn(b, PLAYER_1) in legal
    assert hybrid_fn(b, PLAYER_1) in legal
