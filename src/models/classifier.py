import torch
from torch import nn
from transformers import AutoConfig, AutoModelForSequenceClassification


class MultiLabelClassifier(nn.Module):
    """Transformer backbone with a multi-label classification head."""
    
    def __init__(self, pretrained_name: str, num_classes: int, from_scratch: bool=False,  **config_overrides):
        super().__init__()
        config = AutoConfig.from_pretrained(pretrained_name, num_labels=num_classes, problem_type="multi_label_classification", **config_overrides)
        
        if from_scratch:
            self.model = AutoModelForSequenceClassification.from_config(config)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(pretrained_name, config=config)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # Pass input_ids and attention_mask into self.model and return outputs.logits
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits

