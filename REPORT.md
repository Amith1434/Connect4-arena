# Connect-4 AI Arena — Experimental Report

## 1. Problem

Connect-4 is a deterministic, two-player, zero-sum, perfect-information board game played on a 6-row by 7-column vertical grid. Players alternate dropping pieces into one of the seven columns; gravity settles each piece into the lowest unoccupied row of that column. The objective is to form an unbroken line of four pieces horizontally, vertically, or diagonally before the opponent does, or before all 42 cells are filled (a draw).

Although Connect-4 is theoretically solved as a first-player win with optimal play, its state space (up to $7$ choices per ply over $42$ plies) is large enough that naive exhaustive search is intractable in real time. The goal of this project is to build a clean, immutable Connect-4 engine and evaluate four progressively stronger families of game-playing agents—uniform random play, 1-ply heuristic evaluation, depth-limited Alpha-Beta Minimax, and Monte Carlo Tree Search (MCTS)—in a controlled round-robin tournament.

---

## 2. Algorithms

Six agents are evaluated in the arena:

1. **Random (`random`)**: Selects uniformly at random from all non-full columns. It performs no lookahead and serves as the baseline.
2. **Heuristic (`heuristic`)**: Checks for an immediate 1-ply winning move; if none exists, checks for an immediate opponent winning move to block; otherwise evaluates every legal 1-ply resulting board using `evaluate(board, me)` and selects the highest-scoring column (breaking ties randomly). The evaluation function awards `+5` for each 4-cell window with three friendly pieces and one empty cell, `+2` for two friendly pieces and two empty cells, `-4` for three opponent pieces and one empty cell, and `+3` for each friendly piece in the centre column (`col 3`).
3. **Alpha-Beta Minimax (`ab-d3`, `ab-d5`)**: Depth-limited minimax search with alpha-beta pruning at depths $d = 3$ and $d = 5$. Terminal wins are scored as `1_000_000 + depth` (and losses as `-1_000_000 - depth`) so faster wins and slower losses are strictly preferred. Leaf nodes at `depth == 0` are scored with `evaluate(board, player)`. Candidate moves are ordered centre-first (`[3, 2, 4, 1, 5, 0, 6]`) to maximize alpha-beta cutoffs, and ties at the root are broken randomly.
4. **Monte Carlo Tree Search (`mcts-200`, `mcts-1000`)**: Anytime tree search with budgets of $200$ and $1{,}000$ simulations per move. Each iteration performs:
   - **Selection**: Traverses fully expanded internal nodes using UCT with exploration constant $c = 1.4$.
   - **Expansion**: Expands one untried legal move and marks terminal win/draw states on the node so finished games are never expanded or rolled out further.
   - **Rollout**: Simulates a uniform random game to completion from non-terminal nodes.
   - **Backpropagation**: Credits `+1.0` to `wins` for nodes whose `player_who_moved` matches the winner (`+0.5` on draws). At the root, the most-visited child is selected.

---

## 3. Implementation Notes

- **Immutable Engine**: The board is represented as a `6x7` `numpy.int8` array (`0` empty, `1` Player 1, `2` Player 2; row `0` top, row `5` bottom). `drop(board, col, player)` copies the board before placing a piece, ensuring search trees never corrupt caller state.
- **Fair Tournament Protocol**: To eliminate deterministic repetition and balance first-player advantage, each pairing in `tournament.py` plays $N$ games with sides alternating (`p1` vs `p2` on even games, `p2` vs `p1` on odd games) and the first two plies chosen uniformly at random (`random_opening_moves=2`, seeded for reproducibility).
- **Statistical Reporting**: Win rates are computed as score rates $\frac{\text{wins} + 0.5 \cdot \text{draws}}{\text{games}}$ with 95% Wilson score confidence intervals ($z = 1.96$). Elo ratings are computed sequentially across all played games starting at $1500.0$ with $K = 24.0$.
- **Environment Note**: Because `matplotlib` was not installed in the active Python environment during the benchmark run, CSV outputs (`results/games.csv` and `results/standings.csv`) were generated while PNG chart generation was skipped.

---

## 4. Experiments with Confidence Intervals

The `--quick` round-robin tournament ran all $\binom{6}{2} = 15$ pairings with $N = 10$ games per pairing, producing **150 total games** (50 games per player). Across all 150 games in `results/games.csv`, Player 1 won **79** games, Player 2 won **70** games, and **1** game ended in a draw, with an average game length of **19.42** moves.

Table 1 reports the final standings from `results/standings.csv`:

| Player | Games | Wins | Draws | Losses | Points | Score Rate (%) | 95% Wilson CI (%) | Elo |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `ab-d5` | 50 | 43 | 0 | 7 | 43.0 | 86.0 | [73.8, 93.0] | 1734.0 |
| `ab-d3` | 50 | 34 | 0 | 16 | 34.0 | 68.0 | [54.2, 79.2] | 1612.4 |
| `mcts-1000` | 50 | 34 | 1 | 15 | 34.5 | 69.0 | [55.2, 80.1] | 1599.6 |
| `mcts-200` | 50 | 21 | 0 | 29 | 21.0 | 42.0 | [29.4, 55.8] | 1452.0 |
| `heuristic` | 50 | 17 | 1 | 32 | 17.5 | 35.0 | [23.3, 48.9] | 1398.1 |
| `random` | 50 | 0 | 0 | 50 | 0.0 | 0.0 | [0.0, 7.1] | 1203.9 |

Table 2 summarizes the pairwise head-to-head results (10 games per cell) extracted from `results/games.csv`:

| Row vs Col | `ab-d5` | `ab-d3` | `mcts-1000` | `mcts-200` | `heuristic` | `random` |
|---|---|---|---|---|---|---|
| `ab-d5` | — | 6W-0D-4L | 8W-0D-2L | 9W-0D-1L | 10W-0D-0L | 10W-0D-0L |
| `ab-d3` | 4W-0D-6L | — | 5W-0D-5L | 7W-0D-3L | 8W-0D-2L | 10W-0D-0L |
| `mcts-1000` | 2W-0D-8L | 5W-0D-5L | — | 8W-0D-2L | 9W-1D-0L | 10W-0D-0L |
| `mcts-200` | 1W-0D-9L | 3W-0D-7L | 2W-0D-8L | — | 5W-0D-5L | 10W-0D-0L |
| `heuristic` | 0W-0D-10L | 2W-0D-8L | 0W-1D-9L | 5W-0D-5L | — | 10W-0D-0L |
| `random` | 0W-0D-10L | 0W-0D-10L | 0W-0D-10L | 0W-0D-10L | 0W-0D-10L | — |

---

## 5. Analysis of Why One Player Beats Another

1. **Every structured player dominates `random`**: `random` lost all **50** games (**0.0%**, 95% CI `[0.0, 7.1]`, Elo **1203.9**). Because `random` neither creates threats nor blocks 3-in-a-row, even 1-ply lookahead (`heuristic`) and 200-simulation MCTS (`mcts-200`) sweep it `10W-0D-0L`.
2. **Shallow horizon vs. tactical forks (`heuristic` vs. deeper search)**: `heuristic` finishes at **35.0%** (95% CI `[23.3, 48.9]`, Elo **1398.1**). While it splits evenly with `mcts-200` (`5W-0D-5L`), it loses heavily to `ab-d3` (`2W-0D-8L`), `mcts-1000` (`0W-1D-9L`), and `ab-d5` (`0W-0D-10L`). A 1-ply agent only sees immediate wins and losses, so it walks into two-move forks and double-threat setups that 3-ply and 5-ply search foresee.
3. **Alpha-Beta depth scaling (`ab-d5` vs. `ab-d3`)**: Increasing search depth from 3 to 5 raises overall score rate from **68.0%** (CI `[54.2, 79.2]`, Elo **1612.4**) to **86.0%** (CI `[73.8, 93.0]`, Elo **1734.0**), with `ab-d5` edging `ab-d3` `6W-0D-4L` head-to-head and defeating `mcts-1000` `8W-0D-2L`. Depth 5 looks two plies further ahead, spotting forced combinations and avoiding traps that depth 3 misses.
4. **MCTS simulation scaling (`mcts-1000` vs. `mcts-200`)**: Increasing MCTS simulations from 200 to 1,000 lifts score rate from **42.0%** (CI `[29.4, 55.8]`, Elo **1452.0**) to **69.0%** (CI `[55.2, 80.1]`, Elo **1599.6**), with `mcts-1000` beating `mcts-200` `8W-0D-2L` head-to-head. At 1,000 simulations, MCTS matches `ab-d3` (`5W-0D-5L` head-to-head, overlapping CIs `[55.2, 80.1]` vs. `[54.2, 79.2]`), but still trails `ab-d5` (`2W-0D-8L`), because uniform random rollouts can miss narrow tactical refutations that exact 5-ply alpha-beta search proves deterministically.

---

## 6. Limitations

1. **Sample Size ($N = 10$ per pairing)**: With 10 games per pairing (50 games per player), 95% Wilson confidence intervals remain 15–26 percentage points wide (e.g., `ab-d3` `[54.2, 79.2]` overlaps `mcts-1000` `[55.2, 80.1]`). Larger $N$ (e.g., $N = 20$ or $N = 50$) is needed to separate closely matched agents reliably.
2. **Sequential Elo Ordering**: `compute_elo` processes games in round-robin order without multi-pass convergence, so final Elo ratings have slight sensitivity to game order (explaining why `ab-d3` at 68.0% has Elo **1612.4** while `mcts-1000` at 69.0% has Elo **1599.6**).
3. **Uniform MCTS Rollouts**: `_rollout` uses purely uniform random moves rather than heuristic-guided rollouts (e.g., taking immediate wins during rollouts), which limits tactical sharpness against `ab-d5`.
4. **Missing `matplotlib` in Current Environment**: The PNG visualizations (`winrate_heatmap.png`, `elo_ratings.png`, `strength_vs_depth.png`, `strength_vs_simulations.png`) are implemented in `tournament.py` but could not be rendered until `matplotlib` is installed.
