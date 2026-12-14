"""AI players for Connect-4. Each player is a function (board, player) -> column."""

from __future__ import annotations

import math
import random
from typing import Callable

import numpy as np

from engine import (
    COLS,
    CONNECT_N,
    EMPTY,
    ROWS,
    check_win_at,
    drop,
    is_full,
    legal_moves,
    other_player,
)

CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6]
WIN_SCORE = 1_000_000


def _ordered_legal_moves(board: np.ndarray) -> list[int]:
    """Return legal columns ordered from center outward."""
    legal = set(legal_moves(board))
    return [c for c in CENTER_ORDER if c in legal]


def random_player(board: np.ndarray, player: int) -> int:
    """Choose a uniformly random legal column."""
    del player
    moves = legal_moves(board)
    return random.choice(moves)


def make_random_player(seed: int | None = None) -> Callable[[np.ndarray, int], int]:
    """Return a seeded random player function for reproducible games."""
    rng = random.Random(seed)

    def _player(board: np.ndarray, player: int) -> int:
        """Choose a random legal column using a dedicated RNG."""
        del player
        return rng.choice(legal_moves(board))

    return _player


def _find_winning_move(board: np.ndarray, player: int) -> int | None:
    """Return a column that wins immediately for player, or None."""
    for col in _ordered_legal_moves(board):
        next_board, row = drop(board, col, player)
        if check_win_at(next_board, row, col, player):
            return col
    return None


def win_block_player(board: np.ndarray, player: int) -> int:
    """Take an immediate win, block an immediate loss, or prefer the center."""
    win_col = _find_winning_move(board, player)
    if win_col is not None:
        return win_col

    opp_col = _find_winning_move(board, other_player(player))
    if opp_col is not None:
        return opp_col

    return _ordered_legal_moves(board)[0]


def _iter_windows(board: np.ndarray):
    """Yield every 4-cell horizontal, vertical, and diagonal window on the board."""
    for r in range(ROWS):
        for c in range(COLS - CONNECT_N + 1):
            yield board[r, c : c + CONNECT_N]

    for c in range(COLS):
        for r in range(ROWS - CONNECT_N + 1):
            yield board[r : r + CONNECT_N, c]

    for r in range(ROWS - CONNECT_N + 1):
        for c in range(COLS - CONNECT_N + 1):
            yield np.array([board[r + i, c + i] for i in range(CONNECT_N)])
            yield np.array([board[r + CONNECT_N - 1 - i, c + i] for i in range(CONNECT_N)])


def _score_window_heuristic(window: np.ndarray, me: int, opp: int) -> int:
    """Score a 4-cell window using the heuristic weights (+5, +2, -4)."""
    mine = int(np.sum(window == me))
    theirs = int(np.sum(window == opp))
    empty = int(np.sum(window == EMPTY))

    if mine == 3 and empty == 1:
        return 5
    if mine == 2 and empty == 2:
        return 2
    if theirs == 3 and empty == 1:
        return -4
    return 0


def evaluate(board: np.ndarray, me: int) -> int:
    """Score board for player me across all 4-cell windows and centre column."""
    opp = other_player(me)
    score = int(np.sum(board[:, COLS // 2] == me)) * 3
    for window in _iter_windows(board):
        score += _score_window_heuristic(window, me, opp)
    return score


def heuristic_player(board: np.ndarray, player: int) -> int:
    """Win immediately, else block immediate loss, else pick best evaluate score."""
    win_col = _find_winning_move(board, player)
    if win_col is not None:
        return win_col

    opp_col = _find_winning_move(board, other_player(player))
    if opp_col is not None:
        return opp_col

    best_score: int | None = None
    best_cols: list[int] = []
    for col in legal_moves(board):
        next_board, _ = drop(board, col, player)
        score = evaluate(next_board, player)
        if best_score is None or score > best_score:
            best_score = score
            best_cols = [col]
        elif score == best_score:
            best_cols.append(col)

    return random.choice(best_cols)


def _score_window(window: np.ndarray, player: int, opp: int) -> int:
    """Score a 4-cell window from player's perspective."""
    p_count = int(np.sum(window == player))
    o_count = int(np.sum(window == opp))
    e_count = int(np.sum(window == EMPTY))

    if p_count == 4:
        return 10_000
    if o_count == 4:
        return -10_000
    if p_count == 3 and e_count == 1:
        return 10
    if p_count == 2 and e_count == 2:
        return 2
    if o_count == 3 and e_count == 1:
        return -12
    if o_count == 2 and e_count == 2:
        return -2
    return 0


def evaluate_board(board: np.ndarray, player: int) -> int:
    """Heuristically evaluate a non-terminal board for player."""
    opp = other_player(player)
    score = 0

    center_col = board[:, COLS // 2]
    score += int(np.sum(center_col == player)) * 3
    score -= int(np.sum(center_col == opp)) * 3

    for window in _iter_windows(board):
        score += _score_window(window, player, opp)

    return score


def _candidate_moves(board: np.ndarray, order_moves: bool) -> list[int]:
    """Return legal columns, either centre-first or left-to-right."""
    return _ordered_legal_moves(board) if order_moves else legal_moves(board)


def minimax(
    board: np.ndarray,
    depth: int,
    player: int,
    maximizing: bool = True,
    order_moves: bool = True,
    counter: list[int] | None = None,
) -> tuple[int | None, int]:
    """Run depth-limited minimax search, returning (best_column, score)."""
    if counter is not None:
        counter[0] += 1

    moves = _candidate_moves(board, order_moves)
    if not moves:
        return None, 0
    if depth == 0:
        return None, evaluate(board, player)

    current = player if maximizing else other_player(player)
    best_col = moves[0]

    if maximizing:
        best_score = -WIN_SCORE * 10
        for col in moves:
            next_board, row = drop(board, col, current)
            if check_win_at(next_board, row, col, current):
                return col, WIN_SCORE + depth
            _, score = minimax(
                next_board,
                depth - 1,
                player,
                maximizing=False,
                order_moves=order_moves,
                counter=counter,
            )
            if score > best_score:
                best_score = score
                best_col = col
        return best_col, best_score

    best_score = WIN_SCORE * 10
    for col in moves:
        next_board, row = drop(board, col, current)
        if check_win_at(next_board, row, col, current):
            return col, -WIN_SCORE - depth
        _, score = minimax(
            next_board,
            depth - 1,
            player,
            maximizing=True,
            order_moves=order_moves,
            counter=counter,
        )
        if score < best_score:
            best_score = score
            best_col = col
    return best_col, best_score


def alphabeta(
    board: np.ndarray,
    depth: int,
    player: int,
    maximizing: bool = True,
    order_moves: bool = True,
    counter: list[int] | None = None,
    alpha: int = -WIN_SCORE * 10,
    beta: int = WIN_SCORE * 10,
) -> tuple[int | None, int]:
    """Run depth-limited alpha-beta search, returning (best_column, score)."""
    if counter is not None:
        counter[0] += 1

    moves = _candidate_moves(board, order_moves)
    if not moves:
        return None, 0
    if depth == 0:
        return None, evaluate(board, player)

    current = player if maximizing else other_player(player)
    best_col = moves[0]

    if maximizing:
        best_score = -WIN_SCORE * 10
        for col in moves:
            next_board, row = drop(board, col, current)
            if check_win_at(next_board, row, col, current):
                return col, WIN_SCORE + depth
            _, score = alphabeta(
                next_board,
                depth - 1,
                player,
                maximizing=False,
                order_moves=order_moves,
                counter=counter,
                alpha=alpha,
                beta=beta,
            )
            if score > best_score:
                best_score = score
                best_col = col
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break
        return best_col, best_score

    best_score = WIN_SCORE * 10
    for col in moves:
        next_board, row = drop(board, col, current)
        if check_win_at(next_board, row, col, current):
            return col, -WIN_SCORE - depth
        _, score = alphabeta(
            next_board,
            depth - 1,
            player,
            maximizing=True,
            order_moves=order_moves,
            counter=counter,
            alpha=alpha,
            beta=beta,
        )
        if score < best_score:
            best_score = score
            best_col = col
        beta = min(beta, best_score)
        if alpha >= beta:
            break
    return best_col, best_score


def make_minimax_player(
    depth: int = 4, use_alphabeta: bool = True, order_moves: bool = True
) -> Callable[[np.ndarray, int], int]:
    """Return a search-based player function with random tie-breaking."""
    if depth < 1:
        raise ValueError("Search depth must be at least 1.")

    search_fn = alphabeta if use_alphabeta else minimax

    def _player(board: np.ndarray, player: int) -> int:
        """Choose among the highest-scoring columns, breaking ties randomly."""
        moves = _candidate_moves(board, order_moves)
        best_score: int | None = None
        best_cols: list[int] = []

        for col in moves:
            next_board, row = drop(board, col, player)
            if check_win_at(next_board, row, col, player):
                score = WIN_SCORE + depth
            else:
                _, score = search_fn(
                    next_board,
                    depth - 1,
                    player,
                    maximizing=False,
                    order_moves=order_moves,
                )
            if best_score is None or score > best_score:
                best_score = score
                best_cols = [col]
            elif score == best_score:
                best_cols.append(col)

        return random.choice(best_cols)

    return _player


class _MCTSNode:
    """Tree node for Monte Carlo Tree Search."""

    def __init__(
        self,
        board: np.ndarray,
        to_move: int,
        player_who_moved: int | None = None,
        move: int | None = None,
        parent: _MCTSNode | None = None,
        terminal: bool = False,
        winner: int | None = None,
    ) -> None:
        """Initialize an MCTS node with terminal state and untried moves."""
        self.board = board
        self.to_move = to_move
        self.player_who_moved = player_who_moved
        self.move = move
        self.parent = parent
        self.terminal = terminal
        self.winner = winner
        self.visits = 0
        self.wins = 0.0
        self.children: list[_MCTSNode] = []
        self.untried_moves = [] if terminal else legal_moves(board)


def _uct_select(node: _MCTSNode, c: float = 1.4) -> _MCTSNode:
    """Select the child maximizing the UCT score."""
    log_parent = math.log(node.visits)
    return max(
        node.children,
        key=lambda ch: (ch.wins / ch.visits) + c * math.sqrt(log_parent / ch.visits),
    )


def _expand(node: _MCTSNode) -> _MCTSNode:
    """Expand one untried move from node and return the new child."""
    idx = random.randrange(len(node.untried_moves))
    col = node.untried_moves.pop(idx)
    mover = node.to_move
    next_board, row = drop(node.board, col, mover)

    if check_win_at(next_board, row, col, mover):
        terminal, winner = True, mover
    elif is_full(next_board):
        terminal, winner = True, 0
    else:
        terminal, winner = False, None

    child = _MCTSNode(
        board=next_board,
        to_move=other_player(mover),
        player_who_moved=mover,
        move=col,
        parent=node,
        terminal=terminal,
        winner=winner,
    )
    node.children.append(child)
    return child


def _rollout(board: np.ndarray, to_move: int) -> int:
    """Play a random game from board starting with to_move, returning winner (0=draw)."""
    b = board.copy()
    heights = [ROWS - 1] * COLS
    avail: list[int] = []
    for c in range(COLS):
        r = ROWS - 1
        while r >= 0 and b[r, c] != EMPTY:
            r -= 1
        heights[c] = r
        if r >= 0:
            avail.append(c)

    current = to_move
    while avail:
        idx = random.randrange(len(avail))
        col = avail[idx]
        row = heights[col]
        b[row, col] = current
        heights[col] = row - 1
        if row - 1 < 0:
            avail[idx] = avail[-1]
            avail.pop()

        if check_win_at(b, row, col, current):
            return current
        current = other_player(current)
    return 0


def _backpropagate(node: _MCTSNode | None, winner: int) -> None:
    """Propagate rollout result up to the root, crediting each node's mover."""
    cur = node
    while cur is not None:
        cur.visits += 1
        if cur.player_who_moved is not None:
            if winner == cur.player_who_moved:
                cur.wins += 1.0
            elif winner == 0:
                cur.wins += 0.5
        cur = cur.parent


def mcts_player(n_sims: int = 200) -> Callable[[np.ndarray, int], int]:
    """Return an MCTS player function running n_sims simulations per move."""
    if n_sims < 1:
        raise ValueError("n_sims must be at least 1.")

    def _player(board: np.ndarray, player: int) -> int:
        """Choose the most-visited child move after n_sims MCTS iterations."""
        root = _MCTSNode(board=board.copy(), to_move=player)
        for _ in range(n_sims):
            node = root
            while not node.terminal and not node.untried_moves and node.children:
                node = _uct_select(node, c=1.4)
            if not node.terminal and node.untried_moves:
                node = _expand(node)
            winner = node.winner if node.terminal else _rollout(node.board, node.to_move)
            assert winner is not None
            _backpropagate(node, winner)

        best_visits = max(ch.visits for ch in root.children)
        best_children = [ch for ch in root.children if ch.visits == best_visits]
        chosen = random.choice(best_children).move
        assert chosen is not None
        return chosen

    return _player
