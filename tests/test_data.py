from pathlib import Path

import numpy as np
import pandas as pd
import pandera as pa
import pytest

from src.data.prepare import build_schema, to_multihot


def test_to_multihot():
    result = to_multihot([0, 3, 27], num_classes=28)
    assert len(result) == 28
    assert sum(result) == 3
    assert result[0] == 1 and result[3] == 1 and result[27] == 1
    assert result[1] == 0

def test_schema_accepts_valid_data():
    schema = build_schema(num_classes=4, min_len=2, max_len=100)
    valid_df = pd.DataFrame(
        {
            "text": ["Great work!", "I am very frustrated today."],
            "labels": [[1, 0, 0, 0], [0, 1, 1, 0]],
        }
    )
    validated = schema.validate(valid_df)
    assert len(validated) == 2

@pytest.mark.parametrize(
    "bad_text,bad_labels",
    [
        ("  ", [1, 0, 0, 0]),       # blank whitespace text
        ("x", [1, 0, 0, 0]),        # shorter than min_len=2
        ("valid text", [1, 0, 0]),  # wrong vector length (3 instead of 4)
        ("valid text", [1, 2, 0, 0]), # Non-binary value 2 
    ],
)

def test_schema_rejects_corrupt_data(bad_text, bad_labels):
    schema = build_schema(num_classes=4, min_len=2, max_len=100)
    corrupt_df = pd.DataFrame({"text": [bad_text], "labels": [bad_labels]})
    
    with pytest.raises(pa.errors.SchemaErrors):
        schema.validate(corrupt_df, lazy=True)

@pytest.mark.skipif(
    not Path("data/train.parquet").exists(),
    reason = "Parquet splits not generated yet; run python -m src.data.prepare first."
)

def test_saved_splits_stratification():
    train_df = pd.read_parquet("data/train.parquet")
    val_df = pd.read_parquet("data/val.parquet")
    test_df = pd.read_parquet("data/test.parquet")
    
    assert len(train_df) > len(val_df) > 0
    assert len(test_df) > 0
    
    train_freqs = np.mean(np.stack(train_df["labels"].values), axis=0)
    val_freqs = np.mean(np.stack(val_df["labels"].values), axis=0)
    
    # Every emotion class should have a nearly identical positive ratio in train vs val
    np.testing.assert_allclose(train_freqs, val_freqs, atol=0.015)