from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
import yaml
from datasets import load_dataset
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
def load_config(config_path: Path = PROJECT_ROOT/"configs" / "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
def to_multihot(label_indices: list, num_classes: int) -> list[int]:
    """converts e.g. [2, 15] into [0, 0, 1, ..., 1, ..., 0]"""
    vec = [0] * num_classes
    for idx in label_indices:
        vec[idx] = 1
    return vec

def build_schema(num_classes: int, min_len: int, max_len: int) -> pa.DataFrameSchema:
    """Defines strict data contracts before any training happens"""
    return pa.DataFrameSchema(
        {
            "text": pa.Column( # enforces text must be a python str and can not be null/Nan
                str,
                nullable=False,
                checks=[
                    pa.Check.str_length(min_value=min_len, max_value=max_len), # rejects texts except size 2-1000
                    pa.Check(lambda s: s.str.strip().str.len() > 0, name="not blank"), #Receives the entire pandas series S strips whitespace
                ],                                                          # and ensures no body slipped in " ".
            ),
            "labels": pa.Column(
                object,
                nullable=False,
                checks=[
                    pa.Check(
                        lambda s: s.apply(
                            lambda x: isinstance(x, list)
                            and len(x) == num_classes
                            and set(x).issubset({0, 1})
                        ),
                        name = "valid_multihot_vector",
                    )
                ],
            ),
        }
    )
    
def prepare_data(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = config["data"]
    
    # 1 load raw hugging face dataset and combine into one clean dataFrame
    raw = load_dataset(cfg["dataset_name"], cfg["subset"])
    df = pd.concat([raw["train"].to_pandas(), 
                    raw["validation"].to_pandas(), 
                    raw["test"].to_pandas()], ignore_index=True) # type: ignore
    
    # 2: Clean text and encode multi-hot labels
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= cfg["min_text_length"]].reset_index(drop=True)
    df["labels"] = df["labels"].apply(lambda x: to_multihot(x, cfg["num_classes"]))
    df = df[["text", "labels"]]
    
    # 3. validate contract (raises SchemaError immediately if data is corrupt)
    schema = build_schema(cfg["num_classes"], cfg["min_text_length"], cfg["max_text_length"])
    df = schema.validate(df, lazy=True)
    
    # 4. multi label stratified split (train / val / test)
    X = df["text"].values
    Y = np.array(df["labels"].tolist())
    
    msss_test = MultilabelStratifiedShuffleSplit(n_splits=1,
                                                    test_size=cfg["test_size"], 
                                                    random_state=cfg["random_seed"])
    train_val_idx, test_idx = next(msss_test.split(X, Y))
    
    val_relative_size = cfg["val_size"] / (1 - cfg["test_size"])
    msss_val = MultilabelStratifiedShuffleSplit(n_splits=1, 
                                                test_size=val_relative_size, 
                                                random_state=cfg["random_seed"])
    train_sub_idx, val_sub_idx = next(msss_val.split(X[train_val_idx], Y[train_val_idx]))
    
    train_df = df.iloc[train_val_idx[train_sub_idx]].reset_index(drop=True)
    val_df = df.iloc[train_val_idx[val_sub_idx]].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    config = load_config()
    train_df, val_df, test_df = prepare_data(config)
    
    data_dir = PROJECT_ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    train_df.to_parquet(data_dir /"train.parquet", index=False)
    val_df.to_parquet(data_dir /"val.parquet", index=False)
    test_df.to_parquet(data_dir /"test.parquet", index=False)
    print(f"Saved splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")