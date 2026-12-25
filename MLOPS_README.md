# Connect-4 MLOps Pipeline

**Live App:** [Connect-4 Arcade & Bot Arena](https://amith1434-connect4-arena-streamlit-main-3rm6bj.streamlit.app/) ([Bot Arena](https://amith1434-connect4-arena-streamlit-main-3rm6bj.streamlit.app/pages_arena))

This document describes the MLOps extension for **Connect4-arena**, built without modifying any existing core files (`engine.py`, `players.py`, `tournament.py`, `play.py`, `app.py`).

## Pipeline Architecture

```text
mlops/data_gen.py  -->  mlops/train.py  -->  mlops/evaluate.py  -->  streamlit_main.py
(multiprocessing       (PyTorch CNN,        (4-bot benchmark,       (Existing App +
 self/bot games,        80/20 split,         Wilson 95% CIs,         Live Bot Arena)
 .npz dataset)          ./mlruns + .pt)      results/nn_eval.json)
```

1. **Data Generation (`mlops/data_gen.py`)**: Simulates Connect-4 games between `ab-d5` and `mcts-1000` with random openings (`1..4` plies) using `ProcessPoolExecutor` and fixed per-game seeds, saving `boards`, `players`, `moves`, and `values` (`+1/-1/0`) to `data/connect4_dataset.npz`.
2. **Model (`mlops/model.py`)**: `Connect4Net`, a CPU-friendly 3-layer CNN (`channels=64`) taking a `(3, 6, 7)` mover-perspective tensor (my pieces, opponent pieces, legal-move mask) and outputting 7 policy logits plus a `tanh` value head (`-1..1`).
3. **Training & Tracking (`mlops/train.py`)**: Splits data 80/20 (train/validation), applies horizontal-flip augmentation only to the training split, optimizes `CrossEntropyLoss + MSELoss` with Adam, logs parameters and per-epoch train/val metrics to local MLflow (`./mlruns`), and saves the lowest-validation-loss weights to `models/connect4_net.pt`.
4. **Inference (`mlops/nn_player.py`)**: `nn_player(model_path, mode)` returns `(board, player) -> column` with illegal-move masking in `"policy"` (argmax of policy logits) or `"hybrid"` (alpha-beta search with NN value leaf evaluation).
5. **Evaluation (`mlops/evaluate.py`)**: Benchmarks `"policy"` and `"hybrid"` against `random`, `heuristic`, `ab-d5`, and `mcts-1000` using `tournament.run_match` (alternating sides, 2 random opening moves) and `tournament.wilson_ci`, writes `results/nn_eval.json`, logs to MLflow, and exits non-zero if any matchup falls below `--threshold`.
6. **Multi-Page Streamlit App (`streamlit_main.py`)**: Uses `st.navigation` / `st.Page` to serve:
   - **Existing App** (`pages_existing.py`): Runs `app.py` unmodified via `runpy` while suppressing duplicate `st.set_page_config` calls.
   - **Bot Arena** (`pages_arena.py`): Live bot-vs-bot arena with sidebar bot/slider controls, Start/Pause/Reset, live `st.empty()` board updates, move timing, and a session-persistent scoreboard with Wilson 95% CIs.

---

## Exact Commands

### 1. Install Dependencies
```bash
pip install -r requirements-mlops.txt
```

### 2. Benchmark & Generate Dataset
```bash
python -m mlops.data_gen --benchmark --games 120
python -m mlops.data_gen --games 180
```

### 3. Train Model (Logs to `./mlruns`)
```bash
python -m mlops.train --epochs 25
```
To view MLflow runs locally:
```bash
mlflow ui --backend-store-uri ./mlruns
```

### 4. Evaluate Against Arena Bots
Quick check (`N = 4` games per opponent):
```bash
python -m mlops.evaluate --games 4 --threshold 0.0
```
Full evaluation (`N = 20` games per opponent, fails if any win rate `< 50%`):
```bash
python -m mlops.evaluate --games 20 --threshold 0.5
```

### 5. Run Tests
```bash
python -m pytest -v
```

### 6. Launch Multi-Page Streamlit App
```bash
streamlit run streamlit_main.py
```

---

## Evaluation Results (`results/nn_eval.json`)

Trained on **4,689** positions from **180** `ab-d5` / `mcts-1000` games (80/20 split, best `val_loss = 1.6338`, `val_acc = 52.8%`), evaluated with `N = 20` games per opponent (alternating sides, 2 random opening moves):

| NN Mode | Opponent | Record (W-D-L) | Win Rate | 95% Wilson CI | Avg Moves |
|---|---|---:|---:|---|---:|
| `policy` | `random` | 19-0-1 | 95.0% | [76.4%, 99.1%] | 19.75 |
| `policy` | `heuristic` | 2-0-18 | 10.0% | [2.8%, 30.1%] | 15.65 |
| `policy` | `ab-d5` | 2-0-18 | 10.0% | [2.8%, 30.1%] | 14.35 |
| `policy` | `mcts-1000` | 1-0-19 | 5.0% | [0.9%, 23.6%] | 16.30 |
| `hybrid` (d=3) | `random` | 20-0-0 | 100.0% | [83.9%, 100.0%] | 12.15 |
| `hybrid` (d=3) | `heuristic` | 6-0-14 | 30.0% | [14.5%, 51.9%] | 17.80 |
| `hybrid` (d=3) | `ab-d5` | 0-0-20 | 0.0% | [0.0%, 16.1%] | 19.10 |
| `hybrid` (d=3) | `mcts-1000` | 1-0-19 | 5.0% | [0.9%, 23.6%] | 17.80 |

---

## Limitations & Next Steps

1. **Dataset Size (4,689 positions)**: Capped to fit ~15 minutes of CPU data generation (`416.1s` for 180 games). The value head overfits after ~6 epochs (`val_loss` rises past epoch 6), leaving `policy` at 52.8% validation accuracy and `hybrid` unable to beat `heuristic`, `ab-d5`, or `mcts-1000` yet.
2. **Search Depth Asymmetry**: `hybrid` currently runs at `depth=3` on CPU, whereas `ab-d5` searches 5 plies deep.
3. **Recommended Next Steps**:
   - Generate a larger dataset (e.g., 1,000+ games or fast `ab-d4` self-play) with stronger regularization.
   - Add a transposition table + batched leaf evaluation in `mlops/nn_player.py` so `hybrid` can search to `depth=5` in real time.
   - Run AlphaZero-style self-play fine-tuning using MCTS guided by `Connect4Net`'s policy and value heads.
