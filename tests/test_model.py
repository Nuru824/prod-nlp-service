import pytest
import torch
import torch.nn as nn

from src.models.classifier import MultiLabelClassifier

MODEL_NAME = "distilbert-base-uncased"
NUM_CLASSES = 28

@pytest.fixture
def tiny_model() -> MultiLabelClassifier:
    return MultiLabelClassifier(
        pretrained_name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        from_scratch=True,
    )

def test_forward_shape_and_gradients(tiny_model: MultiLabelClassifier):
    batch_size, seq_len = 4, 16
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    targets = torch.randint(0, 2, (batch_size, NUM_CLASSES)).float()
    
    logits = tiny_model(input_ids=input_ids, attention_mask=attention_mask)
    assert logits.shape == (batch_size, NUM_CLASSES)
    
    loss = nn.BCEWithLogitsLoss()(logits, targets)
    loss.backward()
    
    # confirm gradients propagate back to model parameters without NaNs
    grads = [p.grad for p in tiny_model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(not torch.isnan(g).any() for g in grads)
    
def test_single_batch_overfit(tiny_model: MultiLabelClassifier):
    """Proves forward pass, BCEWithLogitsLoss, and AdamW can memorize 1 batch"""
    tiny_model.train()
    optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=5e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    input_ids = torch.randint(10, 500, (4, 12))
    attention_mask = torch.ones((4, 12), dtype=torch.long)
    targets = torch.zeros((4, NUM_CLASSES), dtype=torch.float32)
    
    targets[0, [0, 5]] = 1.0
    targets[1, [2, 10, 27]] = 1.0
    targets[2, [1]] = 1.0
    targets[3, [7, 14]] = 1.0
    
    initial_loss = None
    for step in range(45):
        optimizer.zero_grad()
        logits = tiny_model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, targets)
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1
    assert loss.item() < initial_loss * 0.1