# train.py
# Baseline training script for Pokémon image classification.
# data loading, training, validation, checkpoint saving, and training

from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
from models.cnn import CNN
import torch
import torch.nn as nn
import os
import argparse
import yaml
import random
import numpy as np
import matplotlib.pyplot as plt

''' in colab
assert torch.cuda.is_available(), "GPU not available. Enable a GPU runtime (cuda) and rerun."
device = torch.device("cuda")
'''
device = torch.device("cpu")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Dataloaders
# Create training and validating data sets
def make_loaders():
    # Note: Look into augmentations?
    transf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])

    train_ds = ImageFolder("small_data/small_train", transform = transf)
    val_ds = ImageFolder("small_data/small_val", transform = transf)
    # Note: try inc num_workers for more cpu
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, train_ds.classes

# Training Utilities
from dataclasses import dataclass
@dataclass
class TrainConfig:
    epochs: int = 6
    lr: float = 1e-3

def accuracy_from_logits(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

# Training Loop
def fit(model, train_loader, val_loader, cfg: TrainConfig):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    train_losses, val_losses, val_accs = [], [], []

    # Main loop
    for ep in range(1, cfg.epochs+1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            # Track training performance
            running_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
        
        train_loss = running_loss / total
        train_acc = correct / total
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)

                val_loss += loss.item() * xb.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
                val_total += xb.size(0)
        
        # Validation metrics
        val_loss /= val_total
        val_acc = val_correct / val_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"Epoch {ep}/{cfg.epochs} "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}")
        
    return {
        'train_losses': train_losses,
        'val_loss': val_losses,
        'val_acc': val_accs,
        'final_val_loss': val_losses[-1],
        'final_val_acc': val_accs[-1]
    }

# Plots
def plot_training_curves(result, out_dir: str = "plots"):
    os.makedirs(out_dir, exist_ok=True)

    train_losses = result['train_losses']
    val_losses = result['val_loss']
    val_accs = result['val_acc']
    epochs = range(1, len(train_losses) + 1)

    # Loss curves
    plt.figure()
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "baseline_loss.png"))
    plt.close()

    # Validation accuracy curve
    plt.figure()
    plt.plot(epochs, val_accs, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "baseline_val_acc.png"))
    plt.close()

# main
def main():
    # Parse config
    args = parse_args()
    cfg = load_config(args.config)

    # Load config
    global batch_size, img_size
    batch_size = cfg["data"]["batch_size"]
    img_size = cfg["data"]["img_size"]
    set_seed(cfg["training"]["seed"])
    epochs = cfg["training"]["epochs"]
    lr = cfg["training"]["lr"]

    # create data loader
    train_loader, val_loader, classes = make_loaders()
    num_classes = len(classes)
    print("Number of classes:", num_classes)

    # model
    model = CNN(num_classes).to(device)

    # Train
    cfg = TrainConfig(epochs, lr)
    result = fit(model, train_loader, val_loader, cfg)
    print("Final val loss:", result['final_val_loss'])
    print("Final val acc:", result['final_val_acc'])

    plot_training_curves(result)

    # Checkpointing
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/baseline.pt")

if __name__ == "__main__":
    main()