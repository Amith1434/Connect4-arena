"""Unit tests for tournament.py and play.py."""

from pathlib import Path

import pytest

from engine import PLAYER_1, new_board
from play import choose_opponent, human_player
from players import make_random_player, win_block_player
from tournament import (
    compute_elo,
    format_standings,
    generate_all_plots,
    pairwise_win_rates,
    parse_args,
    play_game,
    plot_standings,
    run_match,
    run_round_robin,
    run_tournament,
    save_games_csv,
    save_results_csv,
    summarize_standings,
    wilson_ci,
)


def test_run_match_balances_and_validates() -> None:
    """run_match validates game count and returns consistent totals."""
    with pytest.raises(ValueError):
        run_match(win_block_player, win_block_player, games=0)

    rnd = make_random_player(seed=1)
    res = run_match(win_block_player, rnd, games=4)
    assert res["p1_wins"] + res["p2_wins"] + res["draws"] == 4
    assert res["avg_moves"] > 0


def test_run_tournament_and_export(tmp_path: Path) -> None:
    """run_tournament aggregates standings, formats table, and saves CSV."""
    players = {
        "Random": make_random_player(seed=11),
        "WinBlock": win_block_player,
    }
    standings = run_tournament(players, games_per_pair=4)
    assert len(standings) == 2
    assert standings[0]["games"] == 4

    table = format_standings(standings)
    assert "WinBlock" in table
    assert "Random" in table

    csv_file = tmp_path / "standings.csv"
    save_results_csv(standings, csv_file)
    assert csv_file.exists()
    content = csv_file.read_text(encoding="utf-8")
    assert "player,games,wins,draws,losses,points,win_rate_pct" in content

    # plot_standings returns bool without crashing even if matplotlib is absent
    result = plot_standings(standings, tmp_path / "standings.png")
    assert isinstance(result, bool)


def test_human_player_rejects_invalid_then_accepts_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    """human_player retries on non-numeric or out-of-range input and returns valid col."""
    inputs = iter(["abc", "9", "3"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    col = human_player(new_board(), PLAYER_1)
    assert col == 3


def test_round_robin_stats_elo_and_games_csv(tmp_path: Path) -> None:
    """run_round_robin records games, computes Wilson CI/Elo, and exports games.csv."""
    players = {
        "random": make_random_player(seed=5),
        "winblock": win_block_player,
    }
    games = run_round_robin(players, games_per_pair=4, random_opening_moves=2, seed=9)
    assert len(games) == 4
    assert games[0]["p1"] == "random" and games[1]["p1"] == "winblock"

    standings = summarize_standings(games, list(players.keys()))
    assert len(standings) == 2
    assert sum(float(r["elo"]) for r in standings) == pytest.approx(3000.0, abs=0.5)

    rate, low, high = wilson_ci(8, 10)
    assert 0.0 <= low < rate < high <= 1.0

    matrix = pairwise_win_rates(games, list(players.keys()))
    assert matrix.shape == (2, 2)

    games_csv = tmp_path / "games.csv"
    save_games_csv(games, games_csv)
    assert games_csv.exists()
    assert "game_id,p1,p2,winner_side,winner_name,moves" in games_csv.read_text(encoding="utf-8")

    elos = compute_elo(games, list(players.keys()))
    assert set(elos.keys()) == {"random", "winblock"}

    plots = generate_all_plots(games, standings, list(players.keys()), tmp_path)
    assert isinstance(plots, list)


def test_parse_args_quick_and_custom_n() -> None:
    """parse_args supports --quick and --n flags."""
    assert parse_args(["--quick"]).quick is True
    assert parse_args(["--n", "12"]).n == 12


def test_play_game_random_openings() -> None:
    """tournament.play_game supports random opening moves."""
    rnd = make_random_player(seed=3)
    winner, _, moves = play_game(rnd, rnd, random_opening_moves=2)
    assert winner in (0, 1, 2)
    assert moves >= 2


def test_choose_opponent_with_difficulty(monkeypatch: pytest.MonkeyPatch) -> None:
    """choose_opponent selects AI and difficulty preset cleanly."""
    inputs = iter(["3", "2"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    name, fn = choose_opponent()
    assert "Alpha-Beta" in name
    assert fn(new_board(), PLAYER_1) in range(7)
