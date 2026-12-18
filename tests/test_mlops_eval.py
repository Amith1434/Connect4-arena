"""Tests for mlops/evaluate.py threshold logic and JSON reporting."""

from pathlib import Path

import torch

from mlops.evaluate import evaluate_nn, main
from mlops.model import Connect4Net
from players import heuristic_player, random_player


def test_evaluate_threshold_logic(tmp_path: Path, monkeypatch) -> None:
    """evaluate_nn and main return pass/fail accurately against threshold."""
    model_path = tmp_path / "net.pt"
    torch.save(Connect4Net(channels=64).state_dict(), model_path)

    # Speed up test by mocking baseline_opponents to fast bots
    monkeypatch.setattr(
        "mlops.evaluate.baseline_opponents",
        lambda: {"random": random_player, "heuristic": heuristic_player},
    )

    out_pass = tmp_path / "eval_pass.json"
    report, passed = evaluate_nn(
        model_path=model_path,
        modes=["policy"],
        games=2,
        threshold=0.0,
        out_path=out_pass,
        log_mlflow=False,
    )
    assert passed is True
    assert out_pass.exists()
    assert "policy" in report["modes"]

    out_fail = tmp_path / "eval_fail.json"
    exit_code = main(
        [
            "--model",
            str(model_path),
            "--mode",
            "policy",
            "--games",
            "2",
            "--threshold",
            "1.1",
            "--out",
            str(out_fail),
            "--no-mlflow",
        ]
    )
    assert exit_code == 1
