import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from src.dataset import load_reviews, train_val_test_split
from src.hf_dataset import SentimentDataset
from src.transformer_model import DEFAULT_MODEL, load_model, load_tokenizer


def train_one_epoch(model, loader, optimizer, device):
    """Run one fine-tuning epoch and return (avg_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch["labels"].size(0)
        correct += (outputs.logits.argmax(dim=1) == batch["labels"]).sum().item()
        total += batch["labels"].size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_loader(model, loader, device):
    """Evaluate on a DataLoader and return (avg_loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_loss += outputs.loss.item() * batch["labels"].size(0)
        correct += (outputs.logits.argmax(dim=1) == batch["labels"]).sum().item()
        total += batch["labels"].size(0)
    return total_loss / max(total, 1), correct / max(total, 1)
