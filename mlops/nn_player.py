"""Neural network player wrapper supporting policy and hybrid alpha-beta modes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from engine import COLS, PlayerFn, check_win_at, drop, legal_moves, other_player
from mlops.model import Connect4Net, encode_board
from players import CENTER_ORDER, WIN_SCORE


def load_model(model_path: Path | str) -> Connect4Net:
    """Load trained Connect4Net weights onto CPU in eval mode."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    model = Connect4Net(channels=64)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _ordered_legal(board: np.ndarray) -> list[int]:
    """Return legal columns ordered centre-first."""
    legal = set(legal_moves(board))
    return [c for c in CENTER_ORDER if c in legal]


def _policy_ordered_legal(model: Connect4Net, board: np.ndarray, player: int) -> list[int]:
    """Order legal columns by policy logit descending for faster alpha-beta pruning."""
    legal = _ordered_legal(board)
    x = torch.from_numpy(encode_board(board, player)).unsqueeze(0)
    with torch.no_grad():
        logits, _ = model(x)
    scores = logits.squeeze(0).numpy()
    return sorted(legal, key=lambda c: float(scores[c]), reverse=True)


def _nn_value(
    model: Connect4Net,
    board: np.ndarray,
    player: int,
    tt: dict[bytes, int],
) -> int:
    """Evaluate board from player's perspective using the NN value head with caching."""
    key = board.tobytes()
    if key in tt:
        return tt[key]
    x = torch.from_numpy(encode_board(board, player)).unsqueeze(0)
    with torch.no_grad():
        _, val = model(x)
    score = int(round(float(val.item()) * 1000.0))
    tt[key] = score
    return score


def _nn_alphabeta(
    model: Connect4Net,
    board: np.ndarray,
    depth: int,
    player: int,
    maximizing: bool,
    alpha: int,
    beta: int,
    tt: dict[bytes, int],
) -> int:
    """Depth-limited alpha-beta search using NN value head at leaf nodes."""
    moves = _ordered_legal(board)
    if not moves:
        return 0
    if depth == 0:
        return _nn_value(model, board, player, tt)

    current = player if maximizing else other_player(player)
    if maximizing:
        best = -WIN_SCORE * 10
        for col in moves:
            next_board, row = drop(board, col, current)
            if check_win_at(next_board, row, col, current):
                return WIN_SCORE + depth
            score = _nn_alphabeta(model, next_board, depth - 1, player, False, alpha, beta, tt)
            best = max(best, score)
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    best = WIN_SCORE * 10
    for col in moves:
        next_board, row = drop(board, col, current)
        if check_win_at(next_board, row, col, current):
            return -WIN_SCORE - depth
        score = _nn_alphabeta(model, next_board, depth - 1, player, True, alpha, beta, tt)
        best = min(best, score)
        beta = min(beta, best)
        if alpha >= beta:
            break
    return best


def nn_player_from_model(
    model: Connect4Net, mode: str = "hybrid", depth: int = 4
) -> PlayerFn:
    """Create a (board, player) -> column function from an already-loaded model."""
    if mode not in ("policy", "hybrid"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'policy' or 'hybrid'.")

    def _policy_fn(board: np.ndarray, player: int) -> int:
        """Select highest-logit legal column from the policy head."""
        legal = legal_moves(board)
        x = torch.from_numpy(encode_board(board, player)).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(x)
        scores = logits.squeeze(0).numpy().copy()
        mask = np.full(COLS, -np.inf, dtype=np.float32)
        mask[legal] = scores[legal]
        return int(np.argmax(mask))

    def _hybrid_fn(board: np.ndarray, player: int) -> int:
        """Select best column using policy-ordered alpha-beta with NN value leaves."""
        moves = _policy_ordered_legal(model, board, player)
        tt: dict[bytes, int] = {}
        best_col = moves[0]
        best_score = -WIN_SCORE * 10
        for col in moves:
            next_board, row = drop(board, col, player)
            if check_win_at(next_board, row, col, player):
                return col
            score = _nn_alphabeta(
                model,
                next_board,
                depth - 1,
                player,
                False,
                -WIN_SCORE * 10,
                WIN_SCORE * 10,
                tt,
            )
            if score > best_score:
                best_score = score
                best_col = col
        return best_col

    return _policy_fn if mode == "policy" else _hybrid_fn


def nn_player(
    model_path: Path | str, mode: str = "hybrid", depth: int = 4
) -> PlayerFn:
    """Load model_path and return a Connect-4 player function (board, player) -> col."""
    model = load_model(model_path)
    return nn_player_from_model(model, mode=mode, depth=depth)
