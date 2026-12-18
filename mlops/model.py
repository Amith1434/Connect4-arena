"""PyTorch CNN model and board encoding for Connect-4."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from engine import COLS, EMPTY, ROWS, other_player


def encode_board(board: np.ndarray, player: int) -> np.ndarray:
    """Encode a 6x7 board into (3, 6, 7) float32 from player's perspective."""
    opp = other_player(player)
    my_pieces = (board == player).astype(np.float32)
    opp_pieces = (board == opp).astype(np.float32)
    legal_col = (board[0, :] == EMPTY).astype(np.float32)
    legal_mask = np.broadcast_to(legal_col[None, :], (ROWS, COLS)).copy()
    return np.stack([my_pieces, opp_pieces, legal_mask], axis=0)


def encode_batch(boards: np.ndarray, players: np.ndarray) -> np.ndarray:
    """Encode a batch of boards and mover IDs into (N, 3, 6, 7) float32."""
    return np.stack(
        [encode_board(b, int(p)) for b, p in zip(boards, players)],
        axis=0,
    )


class Connect4Net(nn.Module):
    """Lightweight CPU-friendly CNN with policy (7 logits) and value (-1..1) heads."""

    def __init__(self, channels: int = 64) -> None:
        """Initialize convolutional trunk, policy head, and value head."""
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(16 * ROWS * COLS, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, COLS),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(8 * ROWS * COLS, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (policy_logits [B, 7], value [B, 1] in [-1, 1])."""
        feat = self.trunk(x)
        policy = self.policy_head(feat)
        value = self.value_head(feat)
        return policy, value
