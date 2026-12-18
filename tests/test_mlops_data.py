"""Tests for mlops/data_gen.py reproducibility and serialization."""

from pathlib import Path

import numpy as np

from mlops.data_gen import generate_dataset, save_dataset


def test_data_gen_reproducible_with_fixed_seed(tmp_path: Path) -> None:
    """generate_dataset produces identical arrays for the same seed."""
    ds1 = generate_dataset(num_games=2, seed=99, workers=1)
    ds2 = generate_dataset(num_games=2, seed=99, workers=1)

    assert len(ds1["moves"]) > 0
    assert np.array_equal(ds1["boards"], ds2["boards"])
    assert np.array_equal(ds1["players"], ds2["players"])
    assert np.array_equal(ds1["moves"], ds2["moves"])
    assert np.array_equal(ds1["values"], ds2["values"])

    out = tmp_path / "sample.npz"
    save_dataset(ds1, out)
    loaded = np.load(out)
    assert np.array_equal(loaded["boards"], ds1["boards"])
