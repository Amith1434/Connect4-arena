"""Retro pixel-art arcade Streamlit interface for Connect-4 Arena."""

from __future__ import annotations

import html
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from engine import (
    COLS,
    CONNECT_N,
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
)
from players import (
    heuristic_player,
    make_minimax_player,
    mcts_player,
    random_player,
)

AI_PROFILES: dict[str, dict[str, object]] = {
    "Random": {
        "desc": "Drops in random columns. Great for warm-ups.",
        "tag": "LVL 1",
        "factory": lambda: random_player,
    },
    "Heuristic": {
        "desc": "1-ply lookahead: takes wins, blocks threats, values centre.",
        "tag": "LVL 2",
        "factory": lambda: heuristic_player,
    },
    "Minimax": {
        "desc": "Alpha-Beta search (depth 3) with centre-first pruning.",
        "tag": "LVL 3",
        "factory": lambda: make_minimax_player(depth=3),
    },
    "MCTS": {
        "desc": "Monte Carlo Tree Search (200 UCT rollouts per move).",
        "tag": "LVL 4",
        "factory": lambda: mcts_player(n_sims=200),
    },
}


def find_winning_line(board: np.ndarray, player: int) -> list[tuple[int, int]] | None:
    """Return the 4 (row, col) coordinates forming a win for player, or None."""
    directions = ((0, 1), (1, 0), (1, 1), (-1, 1))
    for r in range(ROWS):
        for c in range(COLS):
            if board[r, c] != player:
                continue
            for dr, dc in directions:
                coords = [(r + i * dr, c + i * dc) for i in range(CONNECT_N)]
                if all(
                    0 <= rr < ROWS and 0 <= cc < COLS and board[rr, cc] == player
                    for rr, cc in coords
                ):
                    return coords
    return None


def _init_state() -> None:
    """Initialize Streamlit session state keys on first load."""
    defaults: dict[str, object] = {
        "board": new_board(),
        "turn": PLAYER_1,
        "game_over": False,
        "winner": None,
        "winning_line": None,
        "last_drop": None,
        "ai_key": "Heuristic",
        "ai_thinking": False,
        "scores": {"human": 0, "ai": 0, "draws": 0},
        "sound_on": True,
        "pending_sound": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_board(sound: str | None = "click") -> None:
    """Reset board state while preserving scores and selected AI."""
    st.session_state.board = new_board()
    st.session_state.turn = PLAYER_1
    st.session_state.game_over = False
    st.session_state.winner = None
    st.session_state.winning_line = None
    st.session_state.last_drop = None
    st.session_state.ai_thinking = False
    st.session_state.pending_sound = sound


def _play_sound(sound_type: str | None) -> None:
    """Emit a retro 8-bit Web Audio chiptune effect in the browser."""
    if not sound_type or not st.session_state.sound_on:
        return

    components.html(
        f"""
        <script>
        (function() {{
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (!AudioCtx) return;
            const ctx = new AudioCtx();
            const now = ctx.currentTime;

            function tone(freq, start, dur, type='square', gainVal=0.08) {{
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = type;
                osc.frequency.setValueAtTime(freq, now + start);
                gain.gain.setValueAtTime(gainVal, now + start);
                gain.gain.exponentialRampToValueAtTime(0.001, now + start + dur);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(now + start);
                osc.stop(now + start + dur);
            }}

            const kind = "{sound_type}";
            if (kind === "drop") {{
                tone(520, 0.00, 0.06, 'square', 0.07);
                tone(330, 0.05, 0.09, 'triangle', 0.09);
            }} else if (kind === "click") {{
                tone(880, 0.00, 0.045, 'square', 0.05);
            }} else if (kind === "win") {{
                tone(523.25, 0.00, 0.11, 'square', 0.08);
                tone(659.25, 0.11, 0.11, 'square', 0.08);
                tone(783.99, 0.22, 0.11, 'square', 0.08);
                tone(1046.5, 0.33, 0.28, 'square', 0.10);
            }} else if (kind === "lose") {{
                tone(392.0, 0.00, 0.14, 'sawtooth', 0.07);
                tone(349.2, 0.14, 0.14, 'sawtooth', 0.07);
                tone(311.1, 0.28, 0.14, 'sawtooth', 0.07);
                tone(261.6, 0.42, 0.30, 'sawtooth', 0.08);
            }} else if (kind === "draw") {{
                tone(440, 0.00, 0.12, 'triangle', 0.08);
                tone(440, 0.16, 0.18, 'triangle', 0.08);
            }}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


def _inject_css() -> None:
    """Inject retro pixel-art arcade CSS styles and responsive rules."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');

        .stApp {
            background: radial-gradient(circle at top, #161b3a 0%, #090c1a 65%, #050711 100%);
            color: #e6f4ff;
            font-family: 'VT323', monospace;
        }
        .block-container {
            max-width: 820px;
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }
        .arcade-title {
            font-family: 'Press Start 2P', monospace;
            text-align: center;
            font-size: clamp(1.1rem, 3.2vw, 1.9rem);
            color: #00f5ff;
            text-shadow: 0 0 10px rgba(0, 245, 255, 0.75), 3px 3px 0 #b829ff;
            letter-spacing: 2px;
            margin-bottom: 0.25rem;
        }
        .arcade-subtitle {
            font-family: 'VT323', monospace;
            text-align: center;
            font-size: 1.25rem;
            color: #c4b5fd;
            margin-bottom: 1rem;
        }
        .arcade-panel {
            background: rgba(14, 20, 46, 0.92);
            border: 3px solid #00f5ff;
            box-shadow: 0 0 16px rgba(0, 245, 255, 0.25), inset 0 0 12px rgba(184, 41, 255, 0.22);
            border-radius: 6px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.85rem;
        }
        .score-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.6rem;
            text-align: center;
        }
        .score-box {
            background: #0b1026;
            border: 2px solid #3b4cca;
            border-radius: 4px;
            padding: 0.45rem 0.3rem;
        }
        .score-label {
            font-family: 'Press Start 2P', monospace;
            font-size: 0.58rem;
            color: #94a3b8;
            margin-bottom: 0.3rem;
        }
        .score-val {
            font-family: 'Press Start 2P', monospace;
            font-size: 1.15rem;
        }
        .val-human { color: #ff3b5c; text-shadow: 0 0 8px rgba(255, 59, 92, 0.6); }
        .val-ai { color: #ffe600; text-shadow: 0 0 8px rgba(255, 230, 0, 0.6); }
        .val-draw { color: #00f5ff; text-shadow: 0 0 8px rgba(0, 245, 255, 0.6); }

        .status-banner {
            font-family: 'Press Start 2P', monospace;
            font-size: clamp(0.65rem, 2vw, 0.85rem);
            text-align: center;
            padding: 0.65rem 0.8rem;
            border-radius: 4px;
            border: 2px solid #b829ff;
            background: linear-gradient(90deg, rgba(184,41,255,0.18), rgba(0,245,255,0.16));
            color: #ffffff;
            margin-bottom: 0.75rem;
        }
        .status-sub {
            font-family: 'VT323', monospace;
            font-size: 1.1rem;
            color: #7dd3fc;
            margin-top: 0.25rem;
        }

        /* Drop buttons row */
        div[data-testid="stHorizontalBlock"] button {
            font-family: 'Press Start 2P', monospace !important;
            font-size: 0.7rem !important;
            background: #131c44 !important;
            color: #00f5ff !important;
            border: 2px solid #00f5ff !important;
            border-radius: 4px !important;
            box-shadow: 0 3px 0 #094a5e !important;
            transition: transform 0.08s ease !important;
            min-height: 2.3rem !important;
            padding: 0.25rem 0.35rem !important;
        }
        div[data-testid="stHorizontalBlock"] button:hover:not(:disabled) {
            background: #1c2b66 !important;
            color: #ffe600 !important;
            border-color: #ffe600 !important;
            transform: translateY(-1px);
        }
        div[data-testid="stHorizontalBlock"] button:disabled {
            opacity: 0.38 !important;
        }

        /* Connect-4 Board */
        .board-wrap {
            position: relative;
            width: 100%;
            max-width: 560px;
            margin: 0.35rem auto 1rem auto;
            background: linear-gradient(180deg, #1d4ed8 0%, #143399 100%);
            border: 4px solid #00f5ff;
            box-shadow:
                0 0 24px rgba(0, 245, 255, 0.35),
                0 8px 0 #0b1b59,
                inset 0 0 18px rgba(0, 0, 0, 0.45);
            border-radius: 10px;
            padding: 10px;
            box-sizing: border-box;
        }
        .board-grid {
            display: grid;
            grid-template-columns: repeat(7, 1fr);
            gap: 8px;
            position: relative;
            z-index: 1;
        }
        .cell {
            aspect-ratio: 1 / 1;
            border-radius: 50%;
            background: radial-gradient(circle at 35% 35%, #11183b, #070a18 75%);
            box-shadow: inset 0 4px 8px rgba(0, 0, 0, 0.85), 0 1px 0 rgba(255,255,255,0.16);
            position: relative;
            overflow: hidden;
        }
        .piece {
            width: 100%;
            height: 100%;
            border-radius: 50%;
            position: relative;
        }
        .piece.p1 {
            background: radial-gradient(circle at 32% 28%, #ff9aa8 0%, #ff2e4c 38%, #a80d26 95%);
            box-shadow: inset 0 -4px 6px rgba(0,0,0,0.45), 0 0 10px rgba(255, 46, 76, 0.55);
        }
        .piece.p2 {
            background: radial-gradient(circle at 32% 28%, #fff6a8 0%, #ffe600 40%, #b59400 95%);
            box-shadow: inset 0 -4px 6px rgba(0,0,0,0.4), 0 0 10px rgba(255, 230, 0, 0.55);
        }
        .piece.win-piece {
            animation: winPulse 0.8s infinite alternate ease-in-out;
            box-shadow: 0 0 18px #ffffff, 0 0 28px #00f5ff !important;
            border: 3px solid #ffffff;
            box-sizing: border-box;
        }
        .piece.dropping {
            animation: dropIn 0.34s cubic-bezier(0.22, 0.9, 0.36, 1) forwards;
        }

        @keyframes dropIn {
            0% { transform: translateY(-380%); opacity: 0.7; }
            82% { transform: translateY(4%); opacity: 1; }
            100% { transform: translateY(0%); opacity: 1; }
        }
        @keyframes winPulse {
            from { transform: scale(0.95); filter: brightness(1); }
            to { transform: scale(1.04); filter: brightness(1.3); }
        }

        .win-svg {
            position: absolute;
            inset: 10px;
            width: calc(100% - 20px);
            height: calc(100% - 20px);
            pointer-events: none;
            z-index: 3;
        }
        .gameover-overlay {
            position: absolute;
            inset: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 4;
            pointer-events: none;
            background: rgba(6, 9, 22, 0.42);
            border-radius: 6px;
        }
        .gameover-text {
            font-family: 'Press Start 2P', monospace;
            font-size: clamp(1.1rem, 4.2vw, 2.1rem);
            text-align: center;
            padding: 0.9rem 1.2rem;
            border: 3px solid #ffffff;
            background: rgba(11, 15, 38, 0.9);
            border-radius: 6px;
        }
        .go-win { color: #00f5ff; text-shadow: 0 0 14px #00f5ff, 3px 3px 0 #b829ff; }
        .go-lose { color: #ff3b5c; text-shadow: 0 0 14px #ff3b5c, 3px 3px 0 #4c0519; }
        .go-draw { color: #ffe600; text-shadow: 0 0 14px #ffe600, 3px 3px 0 #713f12; }

        @media (max-width: 640px) {
            .board-wrap { padding: 6px; }
            .board-grid { gap: 5px; }
            .win-svg { inset: 6px; width: calc(100% - 12px); height: calc(100% - 12px); }
            .score-label { font-size: 0.48rem; }
            .score-val { font-size: 0.95rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_board_html(
    board: np.ndarray,
    last_drop: tuple[int, int] | None,
    winning_line: list[tuple[int, int]] | None,
    game_over: bool,
    winner: int | None,
) -> str:
    """Build the HTML/SVG markup for the 7x6 board, pieces, winning line, and overlay."""
    win_set = set(winning_line or [])
    cells_html: list[str] = []

    for r in range(ROWS):
        for c in range(COLS):
            val = int(board[r, c])
            if val == EMPTY:
                cells_html.append('<div class="cell"></div>')
            else:
                cls = ["piece", "p1" if val == PLAYER_1 else "p2"]
                if last_drop == (r, c):
                    cls.append("dropping")
                if (r, c) in win_set:
                    cls.append("win-piece")
                cells_html.append(f'<div class="cell"><div class="{" ".join(cls)}"></div></div>')

    svg_html = ""
    if winning_line and len(winning_line) == CONNECT_N:
        r0, c0 = winning_line[0]
        r1, c1 = winning_line[-1]
        x1 = c0 * 100 + 50
        y1 = r0 * 100 + 50
        x2 = c1 * 100 + 50
        y2 = r1 * 100 + 50
        svg_html = (
            '<svg class="win-svg" viewBox="0 0 700 600" preserveAspectRatio="none">'
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            'stroke="#00f5ff" stroke-width="14" stroke-linecap="round" opacity="0.95" />'
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            'stroke="#ffffff" stroke-width="6" stroke-linecap="round" />'
            "</svg>"
        )

    overlay_html = ""
    if game_over:
        if winner == PLAYER_1:
            msg, cls_name = "YOU WIN!", "go-win"
        elif winner == PLAYER_2:
            msg, cls_name = "YOU LOSE!", "go-lose"
        else:
            msg, cls_name = "GAME DRAW!", "go-draw"
        overlay_html = (
            '<div class="gameover-overlay">'
            f'<div class="gameover-text {cls_name}">{html.escape(msg)}</div>'
            "</div>"
        )

    return (
        '<div class="board-wrap">'
        f'<div class="board-grid">{"".join(cells_html)}</div>'
        f"{svg_html}"
        f"{overlay_html}"
        "</div>"
    )


def _apply_move(col: int, player: int) -> None:
    """Drop a piece for player, update win/draw state, scores, and sound."""
    next_board, row = drop(st.session_state.board, col, player)
    st.session_state.board = next_board
    st.session_state.last_drop = (row, col)

    if check_win_at(next_board, row, col, player):
        st.session_state.game_over = True
        st.session_state.winner = player
        st.session_state.winning_line = find_winning_line(next_board, player)
        st.session_state.ai_thinking = False
        if player == PLAYER_1:
            st.session_state.scores["human"] += 1
            st.session_state.pending_sound = "win"
        else:
            st.session_state.scores["ai"] += 1
            st.session_state.pending_sound = "lose"
        return

    if is_full(next_board):
        st.session_state.game_over = True
        st.session_state.winner = 0
        st.session_state.ai_thinking = False
        st.session_state.scores["draws"] += 1
        st.session_state.pending_sound = "draw"
        return

    st.session_state.pending_sound = "drop"
    if player == PLAYER_1:
        st.session_state.turn = PLAYER_2
        st.session_state.ai_thinking = True
    else:
        st.session_state.turn = PLAYER_1
        st.session_state.ai_thinking = False


def main() -> None:
    """Render the Connect-4 Arcade Streamlit app and handle turn progression."""
    st.set_page_config(
        page_title="Connect-4 Arcade Arena",
        page_icon="🕹️",
        layout="centered",
    )
    _init_state()
    _inject_css()

    st.markdown('<div class="arcade-title">CONNECT-4 ARENA</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="arcade-subtitle">INSERT COIN &bull; RED (YOU) VS YELLOW (AI)</div>',
        unsafe_allow_html=True,
    )

    # Scoreboard
    scores = st.session_state.scores
    st.markdown(
        f"""
        <div class="arcade-panel">
          <div class="score-grid">
            <div class="score-box">
              <div class="score-label">HUMAN (RED)</div>
              <div class="score-val val-human">{scores['human']}</div>
            </div>
            <div class="score-box">
              <div class="score-label">DRAWS</div>
              <div class="score-val val-draw">{scores['draws']}</div>
            </div>
            <div class="score-box">
              <div class="score-label">AI (YELLOW)</div>
              <div class="score-val val-ai">{scores['ai']}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # AI selection
    ai_names = list(AI_PROFILES.keys())
    ai_cols = st.columns(len(ai_names))
    for idx, name in enumerate(ai_names):
        tag = str(AI_PROFILES[name]["tag"])
        is_selected = st.session_state.ai_key == name
        label = f"▶ {name}" if is_selected else f"{name} ({tag})"
        if ai_cols[idx].button(label, key=f"ai_{name}", use_container_width=True):
            st.session_state.ai_key = name
            _reset_board(sound="click")
            st.rerun()

    ai_key = st.session_state.ai_key
    ai_desc = str(AI_PROFILES[ai_key]["desc"])

    # Game status banner
    if st.session_state.game_over:
        status_title = "GAME OVER"
    elif st.session_state.ai_thinking:
        status_title = "AI THINKING..."
    else:
        status_title = "YOUR TURN (RED)"

    st.markdown(
        f"""
        <div class="status-banner">
          {status_title}
          <div class="status-sub">OPPONENT: {ai_key.upper()} &mdash; {html.escape(ai_desc)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Column drop buttons
    legal = set(legal_moves(st.session_state.board))
    disabled_all = st.session_state.game_over or st.session_state.ai_thinking
    btn_cols = st.columns(COLS)
    for c in range(COLS):
        if btn_cols[c].button(
            f"▼ {c}",
            key=f"drop_{c}",
            disabled=disabled_all or (c not in legal),
            use_container_width=True,
        ):
            _apply_move(c, PLAYER_1)
            st.rerun()

    # Board render
    st.markdown(
        _render_board_html(
            st.session_state.board,
            st.session_state.last_drop,
            st.session_state.winning_line,
            st.session_state.game_over,
            st.session_state.winner,
        ),
        unsafe_allow_html=True,
    )

    # Controls + Sound toggle
    ctrl_cols = st.columns(4)
    if ctrl_cols[0].button("NEW GAME", use_container_width=True):
        _reset_board(sound="click")
        st.rerun()
    if ctrl_cols[1].button("RESTART", use_container_width=True):
        _reset_board(sound="click")
        st.rerun()
    if ctrl_cols[2].button("RESET SCORES", use_container_width=True):
        st.session_state.scores = {"human": 0, "ai": 0, "draws": 0}
        st.session_state.pending_sound = "click"
        st.rerun()
    sound_label = "SOUND: ON" if st.session_state.sound_on else "SOUND: OFF"
    if ctrl_cols[3].button(sound_label, use_container_width=True):
        st.session_state.sound_on = not st.session_state.sound_on
        if st.session_state.sound_on:
            st.session_state.pending_sound = "click"
        st.rerun()

    # Play any pending 8-bit sound effect, then clear it
    sound_to_play = st.session_state.pending_sound
    st.session_state.pending_sound = None
    _play_sound(sound_to_play)

    # Execute AI turn after rendering AI THINKING state
    if st.session_state.ai_thinking and not st.session_state.game_over:
        ai_factory = AI_PROFILES[ai_key]["factory"]
        assert callable(ai_factory)
        ai_fn: PlayerFn = ai_factory()
        ai_col = ai_fn(st.session_state.board.copy(), PLAYER_2)
        _apply_move(ai_col, PLAYER_2)
        st.rerun()


if __name__ == "__main__":
    main()
