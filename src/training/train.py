import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import yaml

from src.data.dataset import EmotionDataset
from src.models.classifier import MultiLabelClassifier
from src.training.metrics import compute_multilabel_metrics, find_optimal_thresholds

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """runs inference on validation set and returns (probabilities, ground_truth_targets)"""
    model.eval()
    all_probs, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(batch["labels"].numpy())
    return np.vstack(all_probs), np.vstack(all_targets)

def export_to_onnx(model: nn.Module, max_length: int, save_path: Path) -> None:
    """Exports trained PyTorch model to ONNX format on CPU for fast production serving."""
    model.eval().cpu()
    # Use batch_size=2 so the legacy JIT tracer never freezes batch_size=1 as a constant
    dummy_ids = torch.randint(0, 1000, (2, max_length), dtype=torch.long)
    dummy_mask = torch.ones((2, max_length), dtype=torch.long)

    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(save_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=14,
        dynamo=False,
    )

def train(dry_run: bool=False) -> None:
    with open(PROJECT_ROOT / "configs" / "config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device == "cuda"
    print(f"Training on device: {device} | Mixed precision (fp16): {use_amp} | Dry run: {dry_run}")
    
    # 1. load data/train.parquet and data/val.parquet using pd.read_parquet()
    train_df = pd.read_parquet(PROJECT_ROOT / "data" / "train.parquet")
    val_df = pd.read_parquet(PROJECT_ROOT / "data" / "val.parquet")
    
    if dry_run:
        train_df = train_df.head(64)
        val_df = val_df.head(32)
    # 2. Initialize AutoTokenizer, train/val EmotionDataset, and DataLoaders
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["pretrained_name"])
    train_dataset = EmotionDataset(
        texts=train_df["text"].tolist(),
        labels=train_df["labels"].tolist(),
        tokenizer=tokenizer,
        max_length=model_cfg["max_length"],
    )
    val_dataset = EmotionDataset(
        texts=val_df["text"].tolist(),
        labels=val_df["labels"].tolist(),
        tokenizer=tokenizer,
        max_length=model_cfg["max_length"],
    )
    
    train_loader = DataLoader(train_dataset, batch_size=model_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=model_cfg["batch_size"], shuffle=False)
    
    # 3. Initialize MultiLabelClassifier(...).to(device), AdamW optimizer, and nn.BCEWithLogistLoss()
    model = MultiLabelClassifier(
        pretrained_name=model_cfg["pretrained_name"],
        num_classes=data_cfg["num_classes"],
        from_scratch=dry_run, # skip 260MB download during local CPU dry run
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(model_cfg["learning_rate"]))
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    
    epochs = 1 if dry_run else model_cfg["epochs"]
    best_f1 = -1.0
    best_checkpoint_path = artifacts_dir / "best_model.pt"
    
    # 4. Run the training loop for cfg["model"]["epochs"]
    #   - Use torch.amp.autocast("cuda", enabled=(device.type == "cuda")) + GradScaler for fast T4 fp16 training
    #   - After each epoch, call evaluate(model, val_loader, device)
    #   - Compute default F1 (thresholds = np.full(28, 0.5)) and save best state_dict to artifacts/best_model.pt
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
        avg_train_loss = running_loss / len(train_loader)
        val_probs, val_targets = evaluate(model, val_loader, device)
        default_thresholds = np.full(data_cfg["num_classes"], 0.5, dtype=np.float32)
        val_metrics = compute_multilabel_metrics(val_probs, val_targets, default_thresholds)
        
        print(
            f"Epoch {epoch}/{epochs} | Train loss {avg_train_loss:.4f} |"
            f"Val Macro F1 (@0.5): {val_metrics['macro_f1']:.4f}"
            f"Val Micro F1 (@0.5): {val_metrics['micro_f1']:.4f}"
        )
        
        if val_metrics['macro_f1'] >= best_f1:
            best_f1 = val_metrics['macro_f1']
            torch.save(model.state_dict(), best_checkpoint_path)
    # 5: Reload best_model.pt, run evaluate() on val_loader, call find_optimal_thresholds(),
    # and save thresholds to artifacts/thresholds.json
    model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
    val_probs, val_targets = evaluate(model, val_loader, device)
    
    optimal_thresholds = find_optimal_thresholds(val_probs, val_targets)
    calibrated_metrics = compute_multilabel_metrics(val_probs, val_targets, optimal_thresholds)
    print(
        f"Calibrated Val Metrics -> Macro F1: {calibrated_metrics['macro_f1']:.4f}"
        f"Micro F1: {calibrated_metrics['micro_f1']:.4f}"
    )
    
    with open(artifacts_dir / "thresholds.json", "w") as f:
        json.dump(optimal_thresholds.tolist(), f, indent=2)
    # 6: Save tokenizer to artifacts/tokenizer and call export_to_onnx() to save artifacts/model.onnx
    tokenizer.save_pretrained(artifacts_dir / "tokenizer")
    onnx_path = artifacts_dir / "model.onnx"
    export_to_onnx(model, model_cfg["max_length"], onnx_path)
    print(f"Saved production artifacts to: {artifacts_dir}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run 1 fast epoch on tiny slice")
    args = parser.parse_args()
    train(dry_run=args.dry_run)