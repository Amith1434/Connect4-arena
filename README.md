# Connect-4 AI Arena

> **Note:** This is a **vibe-coded project** — built iteratively through AI-assisted prompting, testing, and live experimentation.

**Live App:** [Connect-4 Arcade & Bot Arena](https://amith1434-connect4-arena-streamlit-main-3rm6bj.streamlit.app/) ([Bot Arena direct link](https://amith1434-connect4-arena-streamlit-main-3rm6bj.streamlit.app/pages_arena))

A Connect-4 game engine, AI player suite, round-robin tournament harness, MLOps neural pipeline, and Streamlit arcade web app written in Python 3.10+.

## Installation

Requires **Python 3.10+**. Allowed dependencies are `numpy`, `matplotlib`, and `pytest`:

```bash
pip install numpy matplotlib pytest
```

> **Note:** `matplotlib` is optional if you only need CSV outputs (`results/games.csv`, `results/standings.csv`); it is required to generate PNG charts.

## Project Structure

- [engine.py](engine.py): Immutable `6x7` `numpy.int8` board (`0` empty, `1` and `2` players, row `0` top, row `5` bottom), `legal_moves`, `drop`, `check_win_at`, `is_full`, and `format_board`.
- [players.py](players.py): AI players implementing `(board, player) -> column`:
  - `random_player`
  - `heuristic_player` (1-ply lookahead with `evaluate`)
  - `minimax` & `alphabeta` (depth-limited search with centre-first move ordering and node counting)
  - `mcts_player(n_sims)` (UCT selection `c=1.4`, expansion, fast rollout, backpropagation)
- [tournament.py](tournament.py): Round-robin arena with alternating sides, 2 random opening moves, Wilson 95% confidence intervals, Elo ratings, CSV export, and PNG chart generation.
- [play.py](play.py): Interactive CLI to play against any AI and difficulty level.
- [tests/](tests/): `pytest` test suite covering engine rules, AI tactics/equivalence, tournament statistics, and CLI input handling.
- [results/](results/): Generated tournament data (`games.csv`, `standings.csv`, and PNG charts when `matplotlib` is installed).
- [BOTS_EXPLAINED.md](BOTS_EXPLAINED.md): Full, plain-language technical guide to how every bot, parameter, search algorithm, and neural network mode works.
- [MLOPS_README.md](MLOPS_README.md): MLOps pipeline guide (`data_gen -> train -> MLflow -> evaluate -> streamlit_main.py`).
- [REPORT.md](REPORT.md): 3-page analysis report based on `results/`.
- [NOTES.md](NOTES.md): Design and environment notes.

## Usage

### Run Tests

```bash
python -m pytest -v
```

### Play Against an AI

```bash
python play.py
```

Example interactive session:
```text
=== Connect-4 AI Arena ===
Choose an opponent:
  1. Random (Easy)
  2. Heuristic (Medium)
  3. Alpha-Beta Minimax (Choose depth)
  4. Monte Carlo Tree Search (Choose simulations)
Select opponent (1-4, default 2): 3

Choose Alpha-Beta difficulty:
  1. Easy (depth 2)
  2. Medium (depth 3)
  3. Hard (depth 5)
Select difficulty (default 2): 2
Play first as X? (Y/n): y

. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
0 1 2 3 4 5 6
Player 1 (X) legal columns: [0, 1, 2, 3, 4, 5, 6]
Choose column (0-6): 3
```

### Run the AI Tournament

Quick mode (`N = 10` games per pairing, 150 games total):

```bash
python tournament.py --quick
```

Custom number of games per pairing (default `N = 20`):

```bash
python tournament.py --n 20
```

Example output (`python tournament.py --quick`):
```text
Running 15 pairings x 10 games (150 total). Estimated runtime: ~737.8s

Completed in 420.6s

Player          G    W    D    L   Win%          95% CI     Elo
---------------------------------------------------------------
ab-d5          50   43    0    7   86.0 [ 73.8,  93.0]  1734.0
ab-d3          50   34    0   16   68.0 [ 54.2,  79.2]  1612.4
mcts-1000      50   34    1   15   69.0 [ 55.2,  80.1]  1599.6
mcts-200       50   21    0   29   42.0 [ 29.4,  55.8]  1452.0
heuristic      50   17    1   32   35.0 [ 23.3,  48.9]  1398.1
random         50    0    0   50    0.0 [  0.0,   7.1]  1203.9

Saved 150 games to C:\Users\91911\OneDrive\Desktop\hello world\results\games.csv
Saved standings to C:\Users\91911\OneDrive\Desktop\hello world\results\standings.csv
```
