# How Every Bot Works — Complete Technical & Viva Guide

This guide explains **every bot, parameter, data structure, and design choice** in **Connect4-arena**, so you can understand the entire system end-to-end and answer any technical question about it.

---

## 1. Common Foundation (`engine.py`)

Every bot—from `random_player` to the PyTorch CNN—shares the exact same interface:

```python
player_fn(board: np.ndarray, player: int) -> int
```

- **Board Representation**: A `6 × 7` `numpy.int8` array (`ROWS = 6`, `COLS = 7`):
  - `0` (`EMPTY`): empty cell
  - `1` (`PLAYER_1`): Player 1 (Red / `X`)
  - `2` (`PLAYER_2`): Player 2 (Yellow / `O`)
  - **Row `0` is the top**, **Row `5` is the bottom**.
- **Core Engine Functions**:
  - `new_board()` → returns `np.zeros((6, 7), dtype=np.int8)`.
  - `legal_moves(board)` → returns `[c for c in range(7) if board[0, c] == 0]`. A column is legal if and only if its top cell (row `0`) is empty.
  - `drop(board, col, player)` → **never mutates `board`**. It copies `board`, finds the lowest empty row (`5` down to `0`), places `player`, and returns `(new_board, row)`. Immutability is critical because search trees (Minimax, Alpha-Beta, MCTS) explore hundreds or thousands of hypothetical moves without corrupting the real game board.
  - `check_win_at(board, r, c, player)` → checks if `(r, c)` completes 4-in-a-row (`CONNECT_N = 4`) along any of the 4 axes: horizontal `(0, 1)`, vertical `(1, 0)`, diagonal down-right `(1, 1)`, or diagonal up-right `(-1, 1)`.
  - `is_full(board)` → `True` when `legal_moves(board)` is empty.

---

## 2. Random Bot (`players.py`)

### Functions
- `random_player(board, player) -> int`
- `make_random_player(seed: int | None = None)`

### How It Works
Calls `legal_moves(board)` and picks a column uniformly at random using `random.choice(moves)` (or a dedicated `random.Random(seed)` instance when `seed` is provided).

### Parameters & Behavior
- **`seed`**: Optional integer for reproducible games in tests and tournaments.
- **Strength**: **0.0%** win rate (`0W-0D-50L`, Elo **1203.9**) in the baseline tournament—serves as the sanity-check floor.

---

## 3. Heuristic Bot (`players.py`)

### Functions
- `evaluate(board, me) -> int`
- `heuristic_player(board, player) -> int`
- *(Also `win_block_player(board, player)` which wins/blocks and falls back to centre-first without window scoring.)*

### How `evaluate(board, me)` Scores a Board
1. **Centre-column control**: Counts how many pieces `me` has in column `3` (`COLS // 2`) and adds **`+3`** per piece (centre pieces participate in the most 4-in-a-row windows).
2. **Sliding 4-cell windows**: `_iter_windows(board)` iterates over every possible 4-cell segment on the board:
   - Horizontal: `6 × 4 = 24` windows
   - Vertical: `7 × 3 = 21` windows
   - Diagonal (`\`): `3 × 4 = 12` windows
   - Anti-diagonal (`/`): `3 × 4 = 12` windows
   - **Total**: **69** four-cell windows.
3. **Window weights** (`_score_window_heuristic`):
   - `3` of `me` + `1` empty → **`+5`**
   - `2` of `me` + `2` empty → **`+2`**
   - `3` of opponent + `1` empty → **`-4`**
   - Mixed windows (both players present) → **`0`** (cannot form 4-in-a-row).
4. **Symmetry**: Because left-to-right mirroring (`np.fliplr(board)`) preserves column `3` and maps every 4-cell window to a corresponding mirrored window, `evaluate(board, me) == evaluate(np.fliplr(board), me)`.

### How `heuristic_player(board, player)` Chooses a Move
1. **Immediate win**: If dropping in any legal column wins immediately, play it.
2. **Immediate block**: Else if the opponent has any column that would win on their next turn, block it.
3. **Best 1-ply evaluation**: Otherwise, simulate `drop(board, col, player)` for every legal column, score the resulting board with `evaluate(next_board, player)`, and pick randomly among the columns tied for the highest score.

### Strength & Limitation
- **Score**: **35.0%** (`17W-1D-32L`, Elo **1398.1**) in the baseline tournament (`10-0` vs `random`, `5-5` vs `mcts-200`, but `0-10` vs `ab-d5`).
- **Why it loses to deeper search**: A 1-ply horizon cannot see **2-move forks** (creating two simultaneous threats) or traps that pay off 3–5 plies later.

---

## 4. Minimax & Alpha-Beta Pruning (`players.py`)

### Functions
- `minimax(board, depth, player, maximizing=True, order_moves=True, counter=None) -> (col, score)`
- `alphabeta(board, depth, player, maximizing=True, order_moves=True, counter=None, alpha=-10_000_000, beta=10_000_000) -> (col, score)`
- `make_minimax_player(depth=4, use_alphabeta=True, order_moves=True)`

### How Minimax Works
Minimax assumes **both players play optimally**:
- On **maximizing** turns (`player` to move), it chooses the move with the **highest** backed-up score.
- On **minimizing** turns (opponent to move), it assumes the opponent chooses the move with the **lowest** backed-up score.
- At `depth == 0`, recursion stops and returns `evaluate(board, player)`.
- At terminal wins/losses:
  - Maximizer win at remaining `depth`: **`WIN_SCORE + depth`** (`1_000_000 + depth`)
  - Minimizer win at remaining `depth`: **`-WIN_SCORE - depth`** (`-1_000_000 - depth`)
  - **Why `+ depth`?** Higher remaining `depth` means the win happens **sooner** (fewer plies from the root), so the bot always prefers a 1-move win over a 3-move win, and delays unavoidable losses as long as possible.

### How Alpha-Beta Pruning Speeds It Up
Alpha-beta maintains two bounds along the recursion:
- **`alpha`**: Best (highest) score the maximizer is already guaranteed along the current path.
- **`beta`**: Best (lowest) score the minimizer is already guaranteed along the current path.
- Whenever **`alpha >= beta`**, the remaining sibling branches cannot affect the final decision and are **pruned** (`break`).
- Alpha-beta returns the **exact same score** as plain minimax (verified in `tests/test_players.py` across 30 random positions at `depth=3`), while visiting far fewer nodes.

### Move Ordering (`CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6]`)
Exploring centre columns first finds strong moves early, tightening `alpha`/`beta` bounds immediately and causing much earlier cutoffs:
- Measured across 30 random positions at `depth=3`:
  - `minimax`: **9,534** nodes (ordered) vs **9,943** nodes (unordered)
  - `alphabeta`: **2,857** nodes (ordered) vs **4,783** nodes (unordered) — **~40.3% fewer nodes** from move ordering, and **~70.0% fewer** than ordered minimax.

### Player Wrapper Tie-Breaking
`make_minimax_player` evaluates all legal root moves and breaks ties **randomly** among columns achieving the exact same best score.

### Parameters & Strength
- **`depth`** (default `4`; tournament uses `ab-d3` and `ab-d5`; Streamlit arena slider `1..6`):
  - `ab-d3`: **68.0%** (`34W-0D-16L`, Elo **1612.4**)
  - `ab-d5`: **86.0%** (`43W-0D-7L`, Elo **1734.0**) — strongest baseline bot.

---

## 5. Monte Carlo Tree Search — MCTS (`players.py`)

### Function
- `mcts_player(n_sims: int = 200)`

### The Four Steps (Repeated `n_sims` Times Per Move)
Each node (`_MCTSNode`) stores `board`, `to_move`, `player_who_moved`, `move`, `parent`, `terminal`, `winner`, `visits`, `wins`, `children`, and `untried_moves`.

1. **Selection (`_uct_select`, `c = 1.4`)**:
   Starting at `root`, while the current node is non-terminal and fully expanded (`untried_moves == []`), pick the child maximizing the **UCT (Upper Confidence Bound for Trees)** formula:
   $$\text{UCT}(\text{child}) = \frac{\text{child.wins}}{\text{child.visits}} + c \sqrt{\frac{\ln(\text{parent.visits})}{\text{child.visits}}}$$
   - First term ($\text{wins} / \text{visits}$): **exploitation** (favor moves with high win rate).
   - Second term ($c \sqrt{\dots}$): **exploration** (revisit under-sampled moves; `c = 1.4` balances both).
2. **Expansion (`_expand`)**:
   If the selected node is non-terminal and has `untried_moves`, pop a random untried column, `drop` the piece, check `check_win_at` / `is_full` to set `terminal` and `winner` on the new child, and move to that child.
   *(Finished/terminal nodes have `untried_moves = []` and are never expanded or rolled out further.)*
3. **Rollout (`_rollout`)**:
   - If `node.terminal` is `True`, skip simulation and use `node.winner` directly.
   - Otherwise, copy `node.board` **once** and play fast uniform-random legal moves in-place until someone wins or the board fills (`0` for draw).
4. **Backpropagation (`_backpropagate`)**:
   Walk from `node` up to `root`, incrementing `visits += 1` at every node, and adding:
   - `wins += 1.0` if `winner == cur.player_who_moved`
   - `wins += 0.5` if `winner == 0` (draw)

### How Perspective Is Handled in MCTS
Each node records **who moved into it** (`player_who_moved`), and `wins` is always counted for `player_who_moved`. Because every child of a parent node was created by `parent.to_move` making a move, `child.wins / child.visits` is **already** the win rate from `parent.to_move`'s perspective. Therefore, UCT maximizes `child.wins / child.visits` at every level of the tree without ever flipping signs.

### Final Move Choice
After `n_sims` iterations, `mcts_player` picks the **most-visited** child of `root` (breaking ties randomly). Visit count is more robust to noisy outliers than raw win rate.

### Parameters & Strength
- **`n_sims`** (default `200`; tournament tests `200` and `1000`; Streamlit arena slider `50..1000`):
  - `mcts-200`: **42.0%** (`21W-0D-29L`, Elo **1452.0**)
  - `mcts-1000`: **69.0%** (`34W-1D-15L`, Elo **1599.6**) — ties `ab-d3` (`5-5` head-to-head), trails `ab-d5` (`2-8`) because uniform random rollouts can miss narrow tactical refutations.

---

## 6. Neural Network Player (`mlops/`)

### 6.1 Board Encoding (`mlops/model.py`)
`encode_board(board, player)` converts a `6 × 7` board into a **`(3, 6, 7)` `float32`** tensor in the **current mover's perspective**:
- **Channel `0`**: `1.0` where `board == player` (my pieces)
- **Channel `1`**: `1.0` where `board == other_player(player)` (opponent pieces)
- **Channel `2`**: legal-move mask (`1.0` in every row of column `c` if `board[0, c] == 0`, else `0.0`)

**Why mover's perspective?** The network only needs to learn *"how good is this board for the player about to move?"* rather than learning separate representations for Player 1 and Player 2.

### 6.2 Model Architecture (`Connect4Net` in `mlops/model.py`)
A lightweight CPU-friendly PyTorch CNN (`channels = 64`):
- **Trunk**: 3 convolutional blocks (`Conv2d(3→64, 3×3, pad=1) + BatchNorm2d + ReLU`, then two `64→64` blocks).
- **Policy Head**: `Conv2d(64→16, 1×1) + ReLU → Flatten (672) → Linear(672→64) + ReLU → Linear(64→7)` → outputs **7 logits** (one per column).
- **Value Head**: `Conv2d(64→8, 1×1) + ReLU → Flatten (336) → Linear(336→64) + ReLU → Linear(64→1) → Tanh` → outputs a scalar in **`[-1, 1]`** (expected game outcome for the current mover).

### 6.3 Data Generation & Training (`mlops/data_gen.py`, `mlops/train.py`)
- **Data Generation**: Uses `ProcessPoolExecutor` across 15 CPU workers (`0.26 games/sec` benchmarked) with fixed per-game seeds (`seed + game_idx`) to simulate **180** games between `ab-d5` and `mcts-1000` (with 1–4 random opening plies), producing **4,689** labeled positions in `416.1s` (`data/connect4_dataset.npz`).
- **Train/Validation Split & Augmentation**:
  - **80/20** random split (`3,751` train / `938` val).
  - Left-right horizontal flip augmentation (`board` mirrored, `col → 6 - col`) applied **only to the training split** (`7,502` augmented training samples), preventing validation leakage.
- **Training & MLflow Tracking**:
  - Optimizer: `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=128`, `epochs=25`.
  - Loss: `CrossEntropyLoss(policy_logits, target_col) + MSELoss(value, target_outcome)`.
  - Best checkpoint saved to `models/connect4_net.pt` at **epoch 6** (`best_val_loss = 1.6338`, `val_policy_acc = 52.8%`), logged with all metrics to `./mlruns`.

### 6.4 Inference Modes (`mlops/nn_player.py`)
`nn_player(model_path, mode, depth=3)` always masks illegal columns (`-inf` on full columns):
1. **`"policy"` mode**: Runs one forward pass and returns `argmax` of the policy logits over legal columns. Fast (0-ply), but no lookahead.
2. **`"hybrid"` mode**: Runs depth-limited alpha-beta search (`depth = 3`) with `CENTER_ORDER`, exact immediate win/loss detection (`WIN_SCORE + depth`), and uses the NN **value head** (`round(val * 1000)`) as the leaf evaluation at `depth == 0`.

### 6.5 Benchmark Results (`results/nn_eval.json`, `N = 20` games per opponent)

| Mode | vs `random` | vs `heuristic` | vs `ab-d5` | vs `mcts-1000` |
|---|---|---|---|---|
| **`policy`** | **95.0%** `[76.4%, 99.1%]` | **10.0%** `[2.8%, 30.1%]` | **10.0%** `[2.8%, 30.1%]` | **5.0%** `[0.9%, 23.6%]` |
| **`hybrid` (d=3)** | **100.0%** `[83.9%, 100.0%]` | **30.0%** `[14.5%, 51.9%]` | **0.0%** `[0.0%, 16.1%]` | **5.0%** `[0.9%, 23.6%]` |

**Why doesn't the NN beat `ab-d5` / `mcts-1000` yet?**
1. **Small dataset (4,689 positions)**: Capped to fit ~15 min of CPU generation; the network starts overfitting after epoch 6.
2. **Search depth gap**: `hybrid` searches 3 plies deep vs `ab-d5`'s 5 plies.
3. **No self-play loop yet**: Supervised learning from 180 games teaches general opening/midgame habits, whereas AlphaZero-style self-play + deeper search is needed to surpass `ab-d5`.

---

## 7. Quick Viva / Q&A Cheat Sheet

- **Q: Why does `drop()` copy the board instead of modifying it in place?**
  - *A:* Search algorithms (Minimax, Alpha-Beta, MCTS) branch over many hypothetical futures from the same board state. Mutating in place would corrupt parent states.
- **Q: Why use Wilson 95% confidence intervals instead of just win percentage?**
  - *A:* Over 10–50 games, raw percentages are noisy. Wilson intervals stay strictly inside `[0%, 100%]` even at 0% or 100% wins and show the true uncertainty range.
- **Q: Why alternate sides and use 2 random opening moves in `tournament.py`?**
  - *A:* Connect-4 has a first-player advantage, and deterministic bots (like `ab-d3` vs `ab-d5`) would otherwise replay the exact same game every time.
- **Q: Why does `mcts_player` pick the most-visited child instead of highest win rate?**
  - *A:* A move tried once that happened to win has a 100% win rate (`1/1`) purely by luck. UCT naturally concentrates visits on the strongest, most reliable move.
- **Q: How did you run `app.py` inside `streamlit_main.py` without modifying `app.py`?**
  - *A:* `pages_existing.py` temporarily replaces `st.set_page_config` with a no-op (since `streamlit_main.py` already called it once) and runs `app.py` via `runpy.run_path(..., run_name="__main__")`.
