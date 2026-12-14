# Notes

## Design Decisions
- **Immutability**: `drop(board, col, player)` always copies the board so search algorithms (like minimax) and tournament loops can branch safely without side effects.
- **Player Interface**: Every AI is a plain function `(board, player) -> column`. Configurable players (`make_random_player`, `make_minimax_player`) are factory functions returning closures with that exact signature.
- **Move Ordering**: `players.py` orders candidate columns center-first (`[3, 2, 4, 1, 5, 0, 6]`), which both improves alpha-beta pruning cutoffs and breaks ties toward stronger center control.
- **Balanced Tournaments**: `run_match` alternates who moves first (`PLAYER_1` vs `PLAYER_2`) across games to neutralize Connect-4's first-player advantage.

## Environment Note
- `matplotlib` was not installed in the active Python environment during setup, so `tournament.plot_standings` imports `matplotlib.pyplot` lazily and returns `False` if unavailable, while `standings.csv` is always written.
