"""Unit tests for Streamlit app helpers in app.py."""

from app import _render_board_html, find_winning_line
from engine import PLAYER_1, PLAYER_2, drop, new_board


def test_find_winning_line_all_directions() -> None:
    """find_winning_line returns 4 coordinates for H, V, and both diagonals."""
    # Horizontal
    bh = new_board()
    for c in range(1, 5):
        bh[5, c] = PLAYER_1
    assert find_winning_line(bh, PLAYER_1) == [(5, 1), (5, 2), (5, 3), (5, 4)]

    # Vertical
    bv = new_board()
    for r in range(2, 6):
        bv[r, 3] = PLAYER_2
    assert find_winning_line(bv, PLAYER_2) == [(2, 3), (3, 3), (4, 3), (5, 3)]

    # Diagonal down-right
    bd1 = new_board()
    for i in range(4):
        bd1[1 + i, 2 + i] = PLAYER_1
    assert find_winning_line(bd1, PLAYER_1) == [(1, 2), (2, 3), (3, 4), (4, 5)]

    # Diagonal up-right
    bd2 = new_board()
    for i in range(4):
        bd2[5 - i, i] = PLAYER_2
    assert find_winning_line(bd2, PLAYER_2) == [(5, 0), (4, 1), (3, 2), (2, 3)]

    # No win
    assert find_winning_line(new_board(), PLAYER_1) is None


def test_render_board_html_win_line_and_overlays() -> None:
    """_render_board_html renders dropping piece, SVG win line, and game-over text."""
    b, r = drop(new_board(), 3, PLAYER_1)
    html_drop = _render_board_html(b, (r, 3), None, False, None)
    assert "dropping" in html_drop
    assert "win-svg" not in html_drop

    win_line = [(5, 0), (5, 1), (5, 2), (5, 3)]
    html_win = _render_board_html(b, None, win_line, True, PLAYER_1)
    assert "win-svg" in html_win
    assert "YOU WIN!" in html_win

    html_lose = _render_board_html(b, None, win_line, True, PLAYER_2)
    assert "YOU LOSE!" in html_lose

    html_draw = _render_board_html(b, None, None, True, 0)
    assert "GAME DRAW!" in html_draw
