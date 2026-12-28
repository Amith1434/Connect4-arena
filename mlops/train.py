"""Train Connect4Net on generated bot data and log to MLflow."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from engine import COLS
from mlops.model import Connect4Net, encode_batch

DEFAULT_DATA = Path("data") / "connect4_dataset.npz"
DEFAULT_MODEL = Path("models") / "connect4_net.pt"
DEFAULT_MLRUNS = Path("mlruns")


def _augment_horizontal_flip(
    boards: np.ndarray, players: np.ndarray, moves: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Double training data by mirroring boards left-to-right."""
    flipped_boards = np.flip(boards, axis=2).copy()
    flipped_moves = (COLS - 1) - moves
    return (
        np.concatenate([boards, flipped_boards], axis=0),
        np.concatenate([players, players], axis=0),
        np.concatenate([moves, flipped_moves], axis=0),
        np.concatenate([values, values], axis=0),
    )


def _load_combined_datasets(
    data_paths: list[Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and concatenate one or more .npz dataset files."""
    boards_list, players_list, moves_list, values_list = [], [], [], []
    for path in data_paths:
        raw = np.load(path)
        boards_list.append(raw["boards"])
        players_list.append(raw["players"])
        moves_list.append(raw["moves"])
        values_list.append(raw["values"])
    return (
        np.concatenate(boards_list, axis=0),
        np.concatenate(players_list, axis=0),
        np.concatenate(moves_list, axis=0),
        np.concatenate(values_list, axis=0),
    )


def _evaluate_loader(
    model: Connect4Net,
    loader: DataLoader,
    ce_loss: nn.Module,
    mse_loss: nn.Module,
) -> tuple[float, float, float]:
    """Return (avg_loss, policy_accuracy, value_mse) on a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb_move, yb_val in loader:
            logits, val = model(xb)
            p_loss = ce_loss(logits, yb_move)
            v_loss = mse_loss(val.squeeze(-1), yb_val)
            loss = p_loss + v_loss
            bs = xb.size(0)
            total_loss += float(loss.item()) * bs
            total_mse += float(v_loss.item()) * bs
            preds = logits.argmax(dim=1)
            correct += int((preds == yb_move).sum().item())
            total += bs

    return total_loss / total, correct / total, total_mse / total


def train_model(
    data_path: Path | list[Path] = DEFAULT_DATA,
    model_out: Path = DEFAULT_MODEL,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Train Connect4Net with an 80/20 split, cosine LR, and MLflow logging."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    paths = [data_path] if isinstance(data_path, Path) else list(data_path)
    boards, players, moves, values = _load_combined_datasets(paths)

    n_total = len(moves)
    perm = rng.permutation(n_total)
    split = int(0.8 * n_total)
    train_idx, val_idx = perm[:split], perm[split:]

    tr_b, tr_p, tr_m, tr_v = _augment_horizontal_flip(
        boards[train_idx], players[train_idx], moves[train_idx], values[train_idx]
    )
    va_b, va_p, va_m, va_v = (
        boards[val_idx],
        players[val_idx],
        moves[val_idx],
        values[val_idx],
    )

    x_train = torch.from_numpy(encode_batch(tr_b, tr_p))
    y_train_m = torch.from_numpy(tr_m.astype(np.int64))
    y_train_v = torch.from_numpy(tr_v.astype(np.float32))

    x_val = torch.from_numpy(encode_batch(va_b, va_p))
    y_val_m = torch.from_numpy(va_m.astype(np.int64))
    y_val_v = torch.from_numpy(va_v.astype(np.float32))

    train_loader = DataLoader(
        TensorDataset(x_train, y_train_m, y_train_v),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val_m, y_val_v),
        batch_size=batch_size,
        shuffle=False,
    )

    model = Connect4Net(channels=64, dropout=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    mse_loss = nn.MSELoss()

    model_out.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(DEFAULT_MLRUNS.resolve().as_uri())
    mlflow.set_experiment("connect4-nn")

    best_val_loss = float("inf")
    best_val_acc = 0.0

    with mlflow.start_run(run_name="connect4_resnet"):
        mlflow.log_params(
            {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "seed": seed,
                "raw_samples": n_total,
                "train_samples_aug": len(y_train_m),
                "val_samples": len(y_val_m),
                "channels": 64,
                "arch": "ResNet2",
            }
        )

        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss_sum = 0.0
            tr_correct = 0
            tr_count = 0

            for xb, yb_move, yb_val in train_loader:
                optimizer.zero_grad()
                logits, val = model(xb)
                loss = ce_loss(logits, yb_move) + mse_loss(val.squeeze(-1), yb_val)
                loss.backward()
                optimizer.step()

                bs = xb.size(0)
                tr_loss_sum += float(loss.item()) * bs
                tr_correct += int((logits.argmax(dim=1) == yb_move).sum().item())
                tr_count += bs

            scheduler.step()
            tr_loss = tr_loss_sum / tr_count
            tr_acc = tr_correct / tr_count
            val_loss, val_acc, val_mse = _evaluate_loader(model, val_loader, ce_loss, mse_loss)

            mlflow.log_metrics(
                {
                    "train_loss": tr_loss,
                    "train_policy_acc": tr_acc,
                    "val_loss": val_loss,
                    "val_policy_acc": val_acc,
                    "val_value_mse": val_mse,
                },
                step=epoch,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                torch.save(model.state_dict(), model_out)

            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
            )

        mlflow.log_metrics({"best_val_loss": best_val_loss, "best_val_acc": best_val_acc})
        mlflow.log_artifact(str(model_out))

    return {"best_val_loss": best_val_loss, "best_val_acc": best_val_acc}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for training Connect4Net."""
    parser = argparse.ArgumentParser(description="Train Connect4Net on CPU.")
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[DEFAULT_DATA],
        help="Input .npz dataset path(s).",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL, help="Output .pt path.")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for training Connect4Net."""
    args = parse_args(argv)
    metrics = train_model(
        data_path=args.data,
        model_out=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print(f"Saved best model to {args.out} | {metrics}")


if __name__ == "__main__":
    main()
