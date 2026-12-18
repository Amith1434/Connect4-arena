"""Generate matplotlib figures from real results and build the formatted .docx report."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import mlflow
from mlflow.tracking import MlflowClient

from tournament import generate_all_plots

RESULTS_DIR = Path("results")
MLRUNS_DIR = Path("mlruns")


def _load_csv_dicts(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of row dictionaries."""
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def generate_tournament_figures() -> list[Path]:
    """Generate heatmap, Elo bar chart, and scaling curves from saved tournament CSVs."""
    games_raw = _load_csv_dicts(RESULTS_DIR / "games.csv")
    games = [
        {
            "game_id": int(r["game_id"]),
            "p1": r["p1"],
            "p2": r["p2"],
            "winner_side": int(r["winner_side"]),
            "winner_name": r["winner_name"],
            "moves": int(r["moves"]),
        }
        for r in games_raw
    ]
    standings_raw = _load_csv_dicts(RESULTS_DIR / "standings.csv")
    standings = [
        {
            "player": r["player"],
            "games": int(r["games"]),
            "wins": int(r["wins"]),
            "draws": int(r["draws"]),
            "losses": int(r["losses"]),
            "points": float(r["points"]),
            "win_rate_pct": float(r["win_rate_pct"]),
            "ci_low_pct": float(r["ci_low_pct"]),
            "ci_high_pct": float(r["ci_high_pct"]),
            "elo": float(r["elo"]),
        }
        for r in standings_raw
    ]
    names = ["ab-d5", "ab-d3", "mcts-1000", "mcts-200", "heuristic", "random"]
    return generate_all_plots(games, standings, names, RESULTS_DIR)


def generate_architecture_figure(out_path: Path) -> Path:
    """Draw the Connect-4 MLOps system & lifecycle architecture diagram."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    boxes = [
        (0.3, 2.3, 1.7, 1.1, "#1d4ed8", "1. Data Gen\nmlops/data_gen.py\n180 games (4,689 pos)"),
        (2.4, 2.3, 1.7, 1.1, "#6d28d9", "2. CNN Model\nmlops/model.py\n3x6x7 -> Policy+Val"),
        (4.5, 2.3, 1.7, 1.1, "#0f766e", "3. Train & Track\nmlops/train.py\n80/20 + MLflow"),
        (6.6, 2.3, 1.6, 1.1, "#b45309", "4. Evaluate\nmlops/evaluate.py\n4 Bots + Wilson CI"),
        (8.5, 2.3, 1.3, 1.1, "#be123c", "5. Serve UI\nstreamlit_main.py\n2-Page App"),
    ]
    for x, y, w, h, color, text in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=color, edgecolor="#0f172a", linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    for x_start, x_end in [(2.08, 2.32), (4.18, 4.42), (6.28, 6.52), (8.28, 8.42)]:
        ax.annotate("", xy=(x_end, 2.85), xytext=(x_start, 2.85), arrowprops=dict(arrowstyle="->", lw=2, color="#334155"))

    bottom_boxes = [
        (0.3, 0.5, 2.6, 1.0, "#334155", "Core Engine (Unmodified)\nengine.py, players.py, tournament.py"),
        (3.5, 0.5, 2.7, 1.0, "#0369a1", "Artifacts & Registry\ndata/*.npz, models/connect4_net.pt, ./mlruns"),
        (6.8, 0.5, 3.0, 1.0, "#1e293b", "Verification & Outputs\n36 pytest tests, results/nn_eval.json, CSVs"),
    ]
    for x, y, w, h, color, text in bottom_boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=color, edgecolor="#0f172a", linewidth=1.2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=8.2)

    ax.set_title("Connect-4 AI Arena: End-to-End MLOps Architecture", fontsize=12, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_training_figure(out_path: Path) -> Path:
    """Plot per-epoch train/val loss and policy accuracy from MLflow."""
    mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())
    client = MlflowClient()
    exp = client.get_experiment_by_name("connect4-nn")
    runs = client.search_runs([exp.experiment_id], filter_string="tags.mlflow.runName = 'connect4_cnn'", order_by=["start_time DESC"], max_results=1)
    run_id = runs[0].info.run_id

    tr_loss = [m.value for m in sorted(client.get_metric_history(run_id, "train_loss"), key=lambda x: x.step)]
    va_loss = [m.value for m in sorted(client.get_metric_history(run_id, "val_loss"), key=lambda x: x.step)]
    tr_acc = [m.value * 100 for m in sorted(client.get_metric_history(run_id, "train_policy_acc"), key=lambda x: x.step)]
    va_acc = [m.value * 100 for m in sorted(client.get_metric_history(run_id, "val_policy_acc"), key=lambda x: x.step)]
    epochs = list(range(1, len(tr_loss) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, tr_loss, label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, va_loss, label="Val Loss", marker="s", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Combined Loss (CE + MSE)")
    ax1.set_title("Training vs Validation Loss")
    ax1.legend()
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(epochs, tr_acc, label="Train Policy Acc (%)", marker="o", markersize=3)
    ax2.plot(epochs, va_acc, label="Val Policy Acc (%)", marker="s", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Policy Accuracy (%)")
    ax2.set_title("Training vs Validation Policy Accuracy")
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_nn_eval_figure(out_path: Path) -> Path:
    """Plot NN policy vs hybrid win rates with 95% Wilson CIs from results/nn_eval.json."""
    data = json.loads((RESULTS_DIR / "nn_eval.json").read_text(encoding="utf-8"))
    opps = ["random", "heuristic", "ab-d5", "mcts-1000"]

    pol_rates = [data["modes"]["policy"][o]["win_rate"] * 100 for o in opps]
    pol_err_lo = [pol_rates[i] - data["modes"]["policy"][o]["ci_low"] * 100 for i, o in enumerate(opps)]
    pol_err_hi = [data["modes"]["policy"][o]["ci_high"] * 100 - pol_rates[i] for i, o in enumerate(opps)]

    hyb_rates = [data["modes"]["hybrid"][o]["win_rate"] * 100 for o in opps]
    hyb_err_lo = [hyb_rates[i] - data["modes"]["hybrid"][o]["ci_low"] * 100 for i, o in enumerate(opps)]
    hyb_err_hi = [data["modes"]["hybrid"][o]["ci_high"] * 100 - hyb_rates[i] for i, o in enumerate(opps)]

    x = list(range(len(opps)))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - w / 2 for i in x], pol_rates, width=w, yerr=[pol_err_lo, pol_err_hi], capsize=4, label="NN Policy", color="#6366f1")
    ax.bar([i + w / 2 for i in x], hyb_rates, width=w, yerr=[hyb_err_lo, hyb_err_hi], capsize=4, label="NN Hybrid (d=3)", color="#0ea5e9")
    ax.axhline(50, color="#ef4444", linestyle="--", linewidth=1, label="50% Threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(opps)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Win Rate (%)")
    ax.set_title("Connect4Net Win Rate vs Arena Bots (N=20, 95% Wilson CI)")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _add_heading(doc: docx.Document, text: str, level: int = 1) -> None:
    """Add a styled heading paragraph matching the academic report layout."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Times New Roman"
    if level == 0:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run.font.size = Pt(15)
        run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    elif level == 1:
        run.font.size = Pt(13)
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    else:
        run.font.size = Pt(11.5)
        run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def _add_body(doc: docx.Document, text: str, bold: bool = False, align: WD_ALIGN_PARAGRAPH | None = None) -> None:
    """Add a Times New Roman body paragraph."""
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)


def _add_table(doc: docx.Document, caption: str, headers: list[str], rows: list[list[str]]) -> None:
    """Add a captioned table with shaded header row."""
    _add_body(doc, caption, bold=True)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for r in cell.paragraphs[0].runs:
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = val
            for r in cell.paragraphs[0].runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
    doc.add_paragraph()


def _add_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float = 5.8) -> None:
    """Embed a centered figure with caption."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    _add_body(doc, caption, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)


def build_docx_report(out_path: Path) -> None:
    """Assemble the complete Connect-4 MLOps report in the sample_report.docx format."""
    generate_tournament_figures()
    arch_fig = generate_architecture_figure(RESULTS_DIR / "fig_architecture.png")
    train_fig = generate_training_figure(RESULTS_DIR / "fig_nn_training.png")
    eval_fig = generate_nn_eval_figure(RESULTS_DIR / "fig_nn_eval.png")

    standings = _load_csv_dicts(RESULTS_DIR / "standings.csv")
    eval_data = json.loads((RESULTS_DIR / "nn_eval.json").read_text(encoding="utf-8"))

    doc = docx.Document()

    # Title Page
    for line in [
        "NEW HORIZON COLLEGE OF ENGINEERING",
        "(Autonomous College Permanently Affiliated to VTU, Approved by AICTE & UGC)",
        "Outer Ring Road, Marathahalli, Bangalore - 560103",
        "Department of Artificial Intelligence & Machine Learning",
        "Academic Year 2026-27 (ODD)",
    ]:
        _add_body(doc, line, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    doc.add_paragraph()
    _add_body(doc, "Report for", align=WD_ALIGN_PARAGRAPH.CENTER)
    _add_heading(doc, "Project on Machine Learning Operations (MLOps) (24AIM54)", level=0)
    _add_body(doc, "On", align=WD_ALIGN_PARAGRAPH.CENTER)
    _add_heading(
        doc,
        "“End-to-End MLOps Pipeline and Multi-Agent Arena for Connect-4 Neural Network Training, Tracking, and Interactive Deployment”",
        level=0,
    )
    doc.add_page_break()

    # Certificate, Acknowledgement, Abstract
    _add_heading(doc, "CERTIFICATE", level=0)
    _add_body(
        doc,
        "Certified that the Project on Machine Learning Operations (MLOps) (24AIM54) titled "
        "“End-to-End MLOps Pipeline and Multi-Agent Arena for Connect-4 Neural Network Training, "
        "Tracking, and Interactive Deployment” is a bonafide work carried out in the Department of "
        "Artificial Intelligence & Machine Learning, New Horizon College of Engineering, Bangalore.",
    )
    _add_heading(doc, "ACKNOWLEDGEMENT", level=0)
    _add_body(
        doc,
        "We express our sincere gratitude to the management, Principal, HoD, and faculty guides of "
        "the Department of Artificial Intelligence & Machine Learning, New Horizon College of Engineering, "
        "for their continuous support and encouragement throughout this MLOps project.",
    )
    _add_heading(doc, "ABSTRACT", level=0)
    _add_body(
        doc,
        "This project extends the Connect4-arena game engine with a complete, CPU-friendly MLOps pipeline "
        "and a two-page Streamlit web application without modifying any existing core modules. First, a "
        "six-agent round-robin tournament (150 games) establishes baseline Elo ratings and 95% Wilson "
        "confidence intervals across Random, Heuristic, Alpha-Beta (depths 3 and 5), and MCTS (200 and 1,000 "
        "simulations). Next, a multiprocessing data generator simulates 180 expert games (4,689 positions) to "
        "train a 3-layer PyTorch CNN (Connect4Net) with an 80/20 train/validation split tracked in local "
        "MLflow (./mlruns). Finally, policy and hybrid alpha-beta neural players are benchmarked against "
        "all four baseline bots and deployed alongside the existing retro arcade UI in streamlit_main.py.",
    )
    doc.add_page_break()

    # Chapter 1
    _add_heading(doc, "CHAPTER-1: INTRODUCTION", level=1)
    _add_heading(doc, "1.1 Introduction", level=2)
    _add_body(
        doc,
        "Connect-4 is a deterministic two-player zero-sum game played on a 6x7 vertical grid. While classical "
        "tree-search algorithms such as Alpha-Beta Minimax and Monte Carlo Tree Search (MCTS) provide strong "
        "play, turning a game-playing prototype into a reproducible Machine Learning Operations (MLOps) system "
        "requires automated data generation, experiment tracking, artifact versioning, statistical evaluation, "
        "and reliable UI serving.",
    )
    _add_heading(doc, "1.2 Objectives", level=2)
    for obj in [
        "1. Preserve Existing Core: Extend Connect4-arena strictly by adding new modules without modifying engine.py, players.py, tournament.py, play.py, or app.py.",
        "2. Reproducible Data Pipeline: Generate fixed-seed bot-vs-bot trajectories in parallel using ProcessPoolExecutor.",
        "3. CPU-Friendly Neural Model & MLflow Tracking: Train Connect4Net with an 80/20 split and log hyperparameters, per-epoch metrics, and model artifacts to ./mlruns.",
        "4. Rigorous Statistical Evaluation: Benchmark policy and hybrid neural players with Wilson 95% confidence intervals and automated threshold exit codes.",
        "5. Multi-Page Streamlit Deployment: Serve the unmodified retro arcade app and a live Bot Arena in streamlit_main.py.",
    ]:
        _add_body(doc, obj)

    _add_heading(doc, "1.3 Proposed System", level=2)
    _add_table(
        doc,
        "Table 1.1: Comparison Between Baseline Prototype and Proposed MLOps System",
        ["Dimension", "Baseline Connect4-arena", "Proposed MLOps Extension"],
        [
            ["Players", "Hand-crafted bots (Random, Heuristic, Alpha-Beta, MCTS)", "Adds PyTorch CNN (policy + hybrid alpha-beta)"],
            ["Data & Training", "None", "Multiprocessing .npz generator + 80/20 PyTorch training"],
            ["Experiment Tracking", "CSV/JSON files only", "Local MLflow (./mlruns) params, metrics & .pt artifacts"],
            ["Evaluation", "Round-robin standings", "Automated 4-bot NN benchmark + CI + exit threshold"],
            ["Web Interface", "Single-page human-vs-AI app.py", "2-page streamlit_main.py (Existing App + Live Bot Arena)"],
        ],
    )
    doc.add_page_break()

    # Chapter 2
    _add_heading(doc, "CHAPTER-2: PROJECT OVERVIEW", level=1)
    _add_heading(doc, "2.1 Project Overview", level=2)
    _add_body(
        doc,
        "The system decouples the deterministic Connect-4 rules engine (engine.py) from MLOps pipelines "
        "(mlops/) and presentation (streamlit_main.py). Every bot implements the shared signature "
        "(board, player) -> column, allowing seamless substitution across tournaments, CLI play, and the live Streamlit arena.",
    )
    _add_heading(doc, "2.2 Architecture Diagram", level=2)
    _add_figure(doc, arch_fig, "Figure 2.1: End-to-End Connect-4 MLOps Lifecycle & System Architecture")
    _add_heading(doc, "2.3 MLOps Tools Used", level=2)
    _add_table(
        doc,
        "Table 2.1: MLOps Technology Stack & Responsibilities",
        ["Tool / Library", "Version / Mode", "Responsibility"],
        [
            ["PyTorch", "2.16.0+cpu", "Connect4Net CNN training and CPU inference"],
            ["MLflow", "3.18.2 (./mlruns)", "Hyperparameter, per-epoch metric, and .pt artifact tracking"],
            ["NumPy", "2.5.5", "6x7 int8 board state, .npz storage, pairwise matrices"],
            ["Matplotlib", "3.11.2", "Heatmaps, Elo bars, scaling curves, training & eval plots"],
            ["Streamlit", "1.67.0", "st.navigation multi-page app and live Bot Arena"],
            ["Pytest", "9.2.0", "36 automated unit & integration tests"],
        ],
    )
    doc.add_page_break()

    # Chapter 3
    _add_heading(doc, "CHAPTER-3: IMPLEMENTATION", level=1)
    _add_heading(doc, "3.1 Dataset Details & Preprocessing Techniques", level=2)
    _add_body(
        doc,
        "mlops/data_gen.py uses ProcessPoolExecutor across 15 workers (benchmark rate: 0.26 games/sec) to "
        "simulate 180 games between Alpha-Beta (depth 5) and MCTS (1,000 simulations) with 1-4 random opening "
        "plies, yielding 4,689 labeled positions in 416.1s (data/connect4_dataset.npz). Boards are encoded in "
        "mover-perspective (3, 6, 7) float32 tensors: channel 0 (my pieces), channel 1 (opponent pieces), and "
        "channel 2 (legal-move column mask). Training data is split 80/20 before applying left-right flip "
        "augmentation solely to the training split.",
    )
    _add_heading(doc, "3.2 Baseline Tournament & Scaling Results", level=2)
    _add_table(
        doc,
        "Table 3.1: Baseline Round-Robin Standings (150 Games, N=10 per Pairing, 2 Random Openings)",
        ["Player", "G", "W", "D", "L", "Win%", "95% Wilson CI", "Elo"],
        [
            [r["player"], r["games"], r["wins"], r["draws"], r["losses"], r["win_rate_pct"], f"[{r['ci_low_pct']}, {r['ci_high_pct']}]", r["elo"]]
            for r in standings
        ],
    )
    _add_figure(doc, RESULTS_DIR / "winrate_heatmap.png", "Figure 3.1: Pairwise Score Rate Heatmap Across Baseline Bots", 5.2)
    _add_figure(doc, RESULTS_DIR / "elo_ratings.png", "Figure 3.2: Baseline Elo Ratings Comparison", 5.2)
    _add_figure(doc, RESULTS_DIR / "strength_vs_depth.png", "Figure 3.3: Alpha-Beta Strength vs Search Depth (3 vs 5)", 4.8)
    _add_figure(doc, RESULTS_DIR / "strength_vs_simulations.png", "Figure 3.4: MCTS Strength vs Simulation Budget (200 vs 1,000)", 4.8)
    doc.add_page_break()

    _add_heading(doc, "3.3 Training, MLflow Tracking & Neural Evaluation", level=2)
    _add_body(
        doc,
        "Connect4Net (3 convolutional layers, 64 channels, policy head + tanh value head) was trained for 25 "
        "epochs with Adam (lr=1e-3, batch_size=128). Best checkpoint was saved at epoch 6 with val_loss=1.6338 "
        "and val_policy_acc=52.8%.",
    )
    _add_figure(doc, train_fig, "Figure 3.5: Connect4Net Training and Validation Curves (Logged via MLflow)")

    eval_rows: list[list[str]] = []
    for mode in ("policy", "hybrid"):
        for opp, s in eval_data["modes"][mode].items():
            eval_rows.append([
                mode,
                opp,
                f"{s['wins']}-{s['draws']}-{s['losses']}",
                f"{s['win_rate']*100:.1f}%",
                f"[{s['ci_low']*100:.1f}%, {s['ci_high']*100:.1f}%]",
                f"{s['avg_moves']:.2f}",
            ])
    _add_table(
        doc,
        "Table 3.2: Connect4Net Evaluation Against Baseline Bots (N=20 per Opponent, results/nn_eval.json)",
        ["Mode", "Opponent", "W-D-L", "Win Rate", "95% Wilson CI", "Avg Moves"],
        eval_rows,
    )
    _add_figure(doc, eval_fig, "Figure 3.6: Neural Network Policy vs Hybrid Win Rates with 95% Wilson CIs", 5.4)

    _add_heading(doc, "3.4 Automated Testing & Multi-Page Streamlit App", level=2)
    _add_body(
        doc,
        "All 36 pytest tests pass across engine rules, AI tactics, tournament statistics, MLOps data "
        "reproducibility, board perspective encoding, evaluation thresholds, and Streamlit helpers. "
        "streamlit_main.py uses st.navigation to serve both the unmodified retro arcade app (app.py via "
        "pages_existing.py) and the live Bot Arena (pages_arena.py).",
    )
    doc.add_page_break()

    # Chapter 4
    _add_heading(doc, "CHAPTER-4: CONCLUSION AND FUTURE ENHANCEMENT", level=1)
    _add_heading(doc, "4.1 Conclusion", level=2)
    _add_body(
        doc,
        "This project delivers a complete, working Connect-4 MLOps prototype: multiprocessing dataset generation, "
        "a PyTorch CNN with policy and value heads, MLflow experiment tracking, automated statistical evaluation, "
        "36 passing pytest tests, and a two-page Streamlit interface preserving the original arcade app.",
    )
    _add_heading(doc, "4.2 Future Enhancements", level=2)
    for enh in [
        "1. Larger Training Dataset: Generate 1,000+ games with stronger regularization to reduce overfitting after epoch 6.",
        "2. Deeper Hybrid Search: Add transposition-table caching and batched leaf inference so hybrid mode searches to depth 5+ in real time.",
        "3. AlphaZero Self-Play Loop: Iteratively train Connect4Net using MCTS guided by the network's own policy and value heads.",
        "4. CI/CD Automation: Add GitHub Actions to run pytest and evaluation threshold gates on every push.",
    ]:
        _add_body(doc, enh)

    _add_heading(doc, "REFERENCES", level=1)
    for ref in [
        "[1] Silver et al., 'Mastering the game of Go without human knowledge,' Nature, 2017.",
        "[2] Browne et al., 'A Survey of Monte Carlo Tree Search Methods,' IEEE TCIAIG, 2012.",
        "[3] Wilson, E. B., 'Probable inference, the law of succession, and statistical inference,' JASA, 1927.",
        "[4] PyTorch, MLflow, and Streamlit Official Documentation (2026).",
    ]:
        _add_body(doc, ref)

    doc.save(str(out_path))
    print(f"Saved formatted report to {out_path}")


if __name__ == "__main__":
    build_docx_report(Path("Connect4_Arena_MLOps_Report.docx"))
