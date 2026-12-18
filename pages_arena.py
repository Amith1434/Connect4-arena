"""Page B: Live Bot-vs-Bot Arena for Connect-4 MLOps."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import streamlit as st

from engine import (
    COLS,
    EMPTY,
    PLAYER_1,
    PLAYER_2,
    ROWS,
    PlayerFn,
    check_win_at,
    drop,
    is_full,
    legal_moves,
    new_board,
    other_player,
)
from players import heuristic_player, make_minimax_player, mcts_player, random_player
from tournament import wilson_ci

MODEL_PATH = Path("models") / "connect4_net.pt"

BOT_CHOICES = [
    "Neural Net (hybrid)",
    "Neural Net (policy)",
    "Random",
    "Heuristic",
    "Alpha-Beta",
    "MCTS",
]


@st.cache_resource
def get_cached_nn_model(model_path: str):
    """Load Connect4Net once and cache it across Streamlit reruns."""
    from mlops.nn_player import load_model

    return load_model(model_path)


def _build_bot(
    kind: str,
    ab_depth: int,
    mcts_sims: int,
    nn_depth: int = 3,
) -> tuple[PlayerFn | None, str | None]:
    """Instantiate a bot function or return (None, error_message) if model missing."""
    if kind in ("Neural Net (hybrid)", "Neural Net (policy)"):
        if not MODEL_PATH.exists():
            return (
                None,
                f"Model file `{MODEL_PATH}` not found. Run `python -m mlops.train` first.",
            )
        try:
            from mlops.nn_player import nn_player_from_model

            model = get_cached_nn_model(str(MODEL_PATH))
            mode = "hybrid" if kind == "Neural Net (hybrid)" else "policy"
            return nn_player_from_model(model, mode=mode, depth=nn_depth), None
        except ImportError as exc:
            return None, f"PyTorch is required for Neural Net bots ({exc})."
    if kind == "Random":
        return random_player, None
    if kind == "Heuristic":
        return heuristic_player, None
    if kind == "Alpha-Beta":
        return make_minimax_player(depth=ab_depth), None
    return mcts_player(n_sims=mcts_sims), None


def _render_arena_board(board: np.ndarray, last_move: tuple[int, int] | None) -> str:
    """Return HTML for the 7x6 live arena board with colored circles."""
    cells: list[str] = []
    for r in range(ROWS):
        for c in range(COLS):
            val = int(board[r, c])
            if val == EMPTY:
                bg = "#0a0e24"
                ring = "inset 0 3px 6px rgba(0,0,0,0.8)"
            elif val == PLAYER_1:
                bg = "radial-gradient(circle at 32% 28%, #ff9aa8 0%, #ef4444 45%, #991b1b 100%)"
                ring = "0 0 10px rgba(239,68,68,0.6)"
            else:
                bg = "radial-gradient(circle at 32% 28%, #fef08a 0%, #eab308 45%, #854d0e 100%)"
                ring = "0 0 10px rgba(234,179,8,0.6)"
            outline = "3px solid #00f5ff" if last_move == (r, c) else "1px solid #1e3a8a"
            cells.append(
                f'<div style="aspect-ratio:1/1;border-radius:50%;background:{bg};'
                f'box-shadow:{ring};border:{outline};"></div>'
            )

    return (
        '<div style="max-width:460px;width:100%;margin:0 auto;background:#1d4ed8;'
        'padding:10px;border-radius:10px;border:3px solid #00f5ff;'
        'box-shadow:0 0 18px rgba(0,245,255,0.28);">'
        '<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:7px;">'
        + "".join(cells)
        + "</div></div>"
    )


def _init_arena_state() -> None:
    """Initialize session state for the live Bot Arena."""
    defaults: dict[str, object] = {
        "arena_board": new_board(),
        "arena_turn": PLAYER_1,
        "arena_running": False,
        "arena_games_done": 0,
        "arena_last_move": None,
        "arena_history": [],
        "arena_times": {PLAYER_1: [], PLAYER_2: []},
        "arena_scores": {"bot1": 0, "bot2": 0, "draws": 0},
        "arena_last_result": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_arena(reset_scores: bool = False) -> None:
    """Reset current board and optionally clear session scoreboard."""
    st.session_state.arena_board = new_board()
    st.session_state.arena_turn = PLAYER_1
    st.session_state.arena_running = False
    st.session_state.arena_last_move = None
    st.session_state.arena_history = []
    st.session_state.arena_times = {PLAYER_1: [], PLAYER_2: []}
    st.session_state.arena_last_result = ""
    if reset_scores:
        st.session_state.arena_games_done = 0
        st.session_state.arena_scores = {"bot1": 0, "bot2": 0, "draws": 0}


def render_arena_page() -> None:
    """Render the Bot Arena page with live board, controls, and Wilson CI scoreboard."""
    _init_arena_state()
    st.title("Bot Arena — Live AI vs AI")
    st.caption("Watch two Connect-4 bots battle in real time with move timing and Wilson CIs.")

    with st.sidebar:
        st.header("Arena Matchup")
        bot1_kind = st.selectbox("Bot 1", BOT_CHOICES, index=0)
        bot2_kind = st.selectbox("Bot 2", BOT_CHOICES, index=4)

        ab_depth = st.slider("Alpha-Beta Depth", min_value=1, max_value=6, value=3)
        mcts_sims = st.slider("MCTS Simulations", min_value=50, max_value=1000, value=200, step=50)
        delay_sec = st.slider("Delay Between Moves (s)", min_value=0.0, max_value=1.5, value=0.25, step=0.05)
        target_games = st.number_input("Games to Play", min_value=1, max_value=50, value=4, step=1)
        swap_sides = st.checkbox("Swap sides each game", value=True)

    bot1_fn, err1 = _build_bot(bot1_kind, ab_depth, mcts_sims)
    bot2_fn, err2 = _build_bot(bot2_kind, ab_depth, mcts_sims)
    for err in (err1, err2):
        if err:
            st.warning(err)

    c1, c2, c3 = st.columns(3)
    if c1.button("Start", use_container_width=True, disabled=(bot1_fn is None or bot2_fn is None)):
        if st.session_state.arena_games_done >= int(target_games):
            _reset_arena(reset_scores=True)
        st.session_state.arena_running = True
    if c2.button("Pause", use_container_width=True):
        st.session_state.arena_running = False
    if c3.button("Reset", use_container_width=True):
        _reset_arena(reset_scores=True)
        st.rerun()

    # Scoreboard with Wilson 95% CI
    sc = st.session_state.arena_scores
    total_played = sc["bot1"] + sc["bot2"] + sc["draws"]
    rate1, lo1, hi1 = wilson_ci(sc["bot1"] + 0.5 * sc["draws"], total_played)
    rate2, lo2, hi2 = wilson_ci(sc["bot2"] + 0.5 * sc["draws"], total_played)

    m1, m2, m3 = st.columns(3)
    m1.metric(
        f"Bot 1 ({bot1_kind})",
        f"{sc['bot1']} W",
        f"{rate1*100:.1f}% [{lo1*100:.1f}%, {hi1*100:.1f}%]" if total_played else "0 games",
    )
    m2.metric("Draws", f"{sc['draws']}", f"{total_played}/{int(target_games)} games")
    m3.metric(
        f"Bot 2 ({bot2_kind})",
        f"{sc['bot2']} W",
        f"{rate2*100:.1f}% [{lo2*100:.1f}%, {hi2*100:.1f}%]" if total_played else "0 games",
    )

    status_ph = st.empty()
    board_ph = st.empty()
    info_col1, info_col2 = st.columns(2)
    hist_ph = info_col1.empty()
    time_ph = info_col2.empty()

    def _draw_snapshot(turn_label: str) -> None:
        """Update live placeholders for status, board, history, and timing."""
        status_ph.info(turn_label)
        board_ph.markdown(
            _render_arena_board(st.session_state.arena_board, st.session_state.arena_last_move),
            unsafe_allow_html=True,
        )
        hist = st.session_state.arena_history[-12:]
        hist_ph.markdown("**Recent Moves:** " + (" → ".join(hist) if hist else "None yet"))
        t1 = st.session_state.arena_times[PLAYER_1]
        t2 = st.session_state.arena_times[PLAYER_2]
        avg1 = f"{(sum(t1)/len(t1))*1000:.1f} ms" if t1 else "-"
        avg2 = f"{(sum(t2)/len(t2))*1000:.1f} ms" if t2 else "-"
        time_ph.markdown(f"**Avg Move Time:** Red `{avg1}` | Yellow `{avg2}`")

    _draw_snapshot(
        st.session_state.arena_last_result
        or f"Ready — Game {st.session_state.arena_games_done + 1} of {int(target_games)}"
    )

    if st.session_state.arena_running and bot1_fn is not None and bot2_fn is not None:
        while (
            st.session_state.arena_running
            and st.session_state.arena_games_done < int(target_games)
        ):
            game_idx = st.session_state.arena_games_done
            swapped = swap_sides and (game_idx % 2 == 1)
            red_bot, red_name, red_key = (
                (bot2_fn, bot2_kind, "bot2") if swapped else (bot1_fn, bot1_kind, "bot1")
            )
            yel_bot, yel_name, yel_key = (
                (bot1_fn, bot1_kind, "bot1") if swapped else (bot2_fn, bot2_kind, "bot2")
            )

            board = st.session_state.arena_board
            turn = st.session_state.arena_turn
            active_fn = red_bot if turn == PLAYER_1 else yel_bot
            active_name = red_name if turn == PLAYER_1 else yel_name
            color_lbl = "Red" if turn == PLAYER_1 else "Yellow"

            _draw_snapshot(
                f"Game {game_idx + 1}/{int(target_games)} — {color_lbl} ({active_name}) thinking..."
            )

            t0 = time.perf_counter()
            col = active_fn(board.copy(), turn)
            dt = time.perf_counter() - t0
            if col not in legal_moves(board):
                col = legal_moves(board)[0]

            board, row = drop(board, col, turn)
            st.session_state.arena_board = board
            st.session_state.arena_last_move = (row, col)
            st.session_state.arena_history.append(f"{color_lbl[0]}:{col}")
            st.session_state.arena_times[turn].append(dt)

            if check_win_at(board, row, col, turn):
                win_key = red_key if turn == PLAYER_1 else yel_key
                st.session_state.arena_scores[win_key] += 1
                st.session_state.arena_games_done += 1
                st.session_state.arena_last_result = (
                    f"Game {game_idx + 1} finished: {color_lbl} ({active_name}) wins!"
                )
                _draw_snapshot(st.session_state.arena_last_result)
                if st.session_state.arena_games_done < int(target_games):
                    time.sleep(max(0.2, delay_sec))
                    st.session_state.arena_board = new_board()
                    st.session_state.arena_turn = PLAYER_1
                    st.session_state.arena_last_move = None
                    st.session_state.arena_history = []
                else:
                    st.session_state.arena_running = False
                break

            if is_full(board):
                st.session_state.arena_scores["draws"] += 1
                st.session_state.arena_games_done += 1
                st.session_state.arena_last_result = f"Game {game_idx + 1} finished: Draw!"
                _draw_snapshot(st.session_state.arena_last_result)
                if st.session_state.arena_games_done < int(target_games):
                    time.sleep(max(0.2, delay_sec))
                    st.session_state.arena_board = new_board()
                    st.session_state.arena_turn = PLAYER_1
                    st.session_state.arena_last_move = None
                    st.session_state.arena_history = []
                else:
                    st.session_state.arena_running = False
                break

            st.session_state.arena_turn = other_player(turn)
            _draw_snapshot(
                f"Game {game_idx + 1}/{int(target_games)} — {color_lbl} ({active_name}) played col {col}"
            )
            if delay_sec > 0:
                time.sleep(delay_sec)

        st.rerun()


render_arena_page()
