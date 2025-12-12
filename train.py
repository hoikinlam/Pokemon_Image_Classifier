# train.py

# Train a Pokémon image classifier using an experiment config (YAML)
import os
import json
import yaml
import time
import random
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
from models.cnn import CNN

# Default dataset root folder (expects train/val subfolders)
FILE_PATH = "data_split"

# Parse CLI arguments so you can pick which YAML config to run
def parse_args():
    # Create argument parser for CLI usage
    parser = argparse.ArgumentParser()

    # Read one YAML per experiment run
    parser.add_argument("--config", type=str, required=True)

    # Allow overriding dataset root without editing code
    parser.add_argument("--data_root", type=str, default=None)

    return parser.parse_args()


# Load YAML config into a Python dictionary
def load_config(path):
    # Open YAML file and parse to dict
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Set random seeds for reproducibility across runs
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Build train/val DataLoaders and return class names
def make_loaders(cfg, data_root: str):
    # Pull image resolution from config
    img_size = cfg["data"]["img_size"]

    # Pull batch size from config
    batch_size = cfg["data"]["batch_size"]

    # Pull num_workers from config
    num_workers = cfg["data"].get("num_workers", 2)

    # Read augmentation flag
    use_augment = bool(cfg.get("training", {}).get("use_augment", False))

    # Define training transforms
    if use_augment:
        # Use randomized crop to encourage scale/position invariance
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
        ])
    else:
        # Use deterministic resize when augmentation is disabled
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

    # Define validation transforms (always deterministic)
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    # Build ImageFolder datasets from train/val directories
    train_ds = ImageFolder(os.path.join(data_root, "train"), transform=train_tf)
    val_ds = ImageFolder(os.path.join(data_root, "val"), transform=val_tf)

    # Create DataLoader for training (shuffle)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    # Create DataLoader for validation (shuffle = false)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Return loaders plus the class name list
    return train_loader, val_loader, train_ds.classes


# Run one training experiment and return metrics + paths
def fit(model, train_loader, val_loader, cfg, run_dir: str, device):
    # Pull training hyperparameters from config
    epochs = int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["lr"])

    # Pull optional weight decay
    weight_decay = float(cfg["training"].get("weight_decay", 0.0))

    # Choose loss for multi-class classification
    criterion = nn.CrossEntropyLoss()

    # Use AdamW when weight decay is set, otherwise Adam
    if weight_decay and weight_decay > 0.0:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Choose scheduler type from config
    sched_name = str(cfg["training"].get("scheduler", "none")).lower()

    # Create a learning rate scheduler
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif sched_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    else:
        scheduler = None

    # Track history for plotting and report tables
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "best_val_acc": 0.0,
        "best_epoch": -1,
    }

    ckpt_dir = os.path.join(run_dir, "checkpoints")

    os.makedirs(ckpt_dir, exist_ok=True)

    # Track the best model state on validation accuracy
    best_val_acc = -1.0

    # Loop over epochs
    for epoch in range(1, epochs + 1):
        # Switch model into training mode
        model.train()

        # Accumulate training loss across batches
        train_loss_sum = 0.0

        # Count training samples for averaging
        train_count = 0

        # Iterate over training batches
        for xb, yb in train_loader:
            # Move batch to device
            xb = xb.to(device)
            yb = yb.to(device)

            # Reset gradients
            optimizer.zero_grad()

            # Forward pass to get logits
            logits = model(xb)

            # Compute cross-entropy loss
            loss = criterion(logits, yb)

            # Backpropagate
            loss.backward()

            # Update model parameters
            optimizer.step()

            # Accumulate loss weighted by batch size
            train_loss_sum += float(loss.item()) * xb.size(0)

            # Accumulate number of samples
            train_count += xb.size(0)

        # Compute average training loss for the epoch
        train_loss = train_loss_sum / max(1, train_count)

        # Switch model into evaluation mode
        model.eval()

        # Accumulate validation loss across batches
        val_loss_sum = 0.0

        # Count correct predictions
        correct = 0

        # Count validation samples
        total = 0

        # Disable gradients during validation
        with torch.no_grad():
            # Iterate over validation batches
            for xb, yb in val_loader:
                # Move batch to device
                xb = xb.to(device)
                yb = yb.to(device)

                # Forward pass to get logits
                logits = model(xb)

                # Compute validation loss
                loss = criterion(logits, yb)

                # Accumulate validation loss weighted by batch size
                val_loss_sum += float(loss.item()) * xb.size(0)

                # Convert logits to predicted class IDs
                preds = torch.argmax(logits, dim=1)

                # Count correct predictions
                correct += int((preds == yb).sum().item())

                # Count samples
                total += xb.size(0)

        # Compute average validation loss
        val_loss = val_loss_sum / max(1, total)

        # Compute validation accuracy
        val_acc = correct / max(1, total)

        # Step scheduler after each epoch
        if scheduler is not None:
            scheduler.step()

        # Record epoch history for plots and analysis
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:3d}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        # Save checkpoint when validation accuracy improves
        if val_acc > best_val_acc:
            # Update best score tracker
            best_val_acc = val_acc

            # Record best epoch
            history["best_epoch"] = epoch

            # Record best val acc
            history["best_val_acc"] = float(best_val_acc)

            # Save best checkpoint path
            best_path = os.path.join(ckpt_dir, "best.pt")

            # Save either plain state_dict or a dict wrapper (compatible with eval.py)
            torch.save({"model_state_dict": model.state_dict()}, best_path)

    # Return training history and best checkpoint path
    return history, os.path.join(ckpt_dir, "best.pt")


# Save training curves to disk as PNGs
def save_plots(history, out_dir: str):
    plot_dir = os.path.join(out_dir, "plots")

    os.makedirs(plot_dir, exist_ok=True)

    # Plot training and validation loss curves
    plt.figure()
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "loss.png"), dpi=200)
    plt.close()

    # Plot validation accuracy curve
    plt.figure()
    plt.plot(history["val_acc"], label="val_acc")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "val_acc.png"), dpi=200)
    plt.close()


def main():
    args = parse_args()

    cfg = load_config(args.config)

    exp_name = cfg.get("experiment_name", os.path.splitext(os.path.basename(args.config))[0])

    data_root = args.data_root if args.data_root is not None else FILE_PATH

    seed = int(cfg.get("training", {}).get("seed", 0))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, class_names = make_loaders(cfg, data_root)

    print(f"Number of classes: {len(class_names)}")

    # Pull architecture knobs from config
    use_batchnorm = bool(cfg.get("training", {}).get("use_batchnorm", False))
    dropout = float(cfg.get("training", {}).get("dropout", 0.0))

    # Build the model with config-controlled BN/dropout
    model = CNN(len(class_names), use_batchnorm=use_batchnorm, dropout=dropout).to(device)

    # Create run directory with experiment name and timestamp to avoid overwriting
    run_dir = os.path.join("runs", exp_name)

    # Ensure run directory exists
    os.makedirs(run_dir, exist_ok=True)

    # Save a copy of the config used for this run
    with open(os.path.join(run_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    # Train model and save best checkpoint
    history, best_ckpt = fit(model, train_loader, val_loader, cfg, run_dir, device)

    # Save training curves 
    save_plots(history, run_dir)

    # Compact JSON summary of results
    summary = {
        "experiment_name": exp_name,
        "config": args.config,
        "best_checkpoint": best_ckpt,
        "best_epoch": history["best_epoch"],
        "best_val_acc": history["best_val_acc"],
        "epochs": int(cfg["training"]["epochs"]),
        "img_size": int(cfg["data"]["img_size"]),
        "batch_size": int(cfg["data"]["batch_size"]),
    }

    # Save JSON results summary to run folder
    with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved best checkpoint to: {best_ckpt}")


if __name__ == "__main__":
    main()
