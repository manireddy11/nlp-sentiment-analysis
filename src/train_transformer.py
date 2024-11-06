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

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for sentiment classification")
    parser.add_argument("--data", default="data/sample_reviews.csv")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--output-dir", default="artifacts/distilbert_sentiment")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts, labels = load_reviews(args.data)
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = train_val_test_split(texts, labels)
    tokenizer = load_tokenizer(args.model_name)
    model = load_model(args.model_name, num_labels=2).to(device)
    train_ds = SentimentDataset(tr_x, tr_y, tokenizer, max_length=args.max_length)
    val_ds = SentimentDataset(va_x, va_y, tokenizer, max_length=args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device)
        va_loss, va_acc = evaluate_loader(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        print(f"epoch {epoch}/{args.epochs} | train_loss {tr_loss:.4f} train_acc {tr_acc:.3f} | val_loss {va_loss:.4f} val_acc {va_acc:.3f}")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("saved model to", args.output_dir)


if __name__ == "__main__":
    main()
