import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class EmotionDataset(Dataset):
    """Pytorch Dataset converting raw-text and multi-hot labels into model-ready tensors"""
    
    def __init__(
            self, 
            texts: list[str],
            labels: list[list[int]],
            tokenizer: PreTrainedTokenizerBase,
            max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self) -> int:        
        return len(self.texts)
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(text, padding="max_length", 
                                truncation=True, 
                                max_length=self.max_length, 
                                return_tensors="pt")
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.float32)
        }
if __name__ == "__main__":
    from pathlib import Path

    import pandas as pd
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    
    project_root = Path(__file__).resolve().parents[2]
    df = pd.read_parquet(project_root / "data" / "train.parquet").head(8)
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    dataset = EmotionDataset(
        texts=df["text"].tolist(),
        labels=df["labels"].tolist(),
        tokenizer=tokenizer,
        max_length=128,
    )
    
    # check a single sample (__getitem__)
    sample = dataset[0]
    print("Single item Shapes:", {k: tuple(v.shape) for k, v in sample.items()})
    print("Single item dtypes:", {k: v.dtype for k, v in sample.items()})
    
    # Check batching via pytorch DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    print("Batch shapes:", {k: tuple(v.shape) for k, v in batch.items()})