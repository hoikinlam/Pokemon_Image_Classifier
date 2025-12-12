# eval.py
# Evaluate a trained image classifier checkpoint on a test set
import os
import json
import argparse
import torch
import numpy as np

from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
from PIL import Image
from models.cnn import CNN
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# Default dataset root folder (expects test subfolder)
FILE_PATH = "data_split"

# Parse CLI args so evaluation can be run per experiment config
def parse_args():
    # Create parser for evaluation options
    parser = argparse.ArgumentParser()

    # Path to checkpoint file to evaluate
    parser.add_argument("--checkpoint", type=str, required=True)

    # Config file used to train this run (for img_size/batch_size/model knobs)
    parser.add_argument("--config", type=str, required=True)

    # Optional override for the test directory
    parser.add_argument("--test_dir", type=str, default=None)

    return parser.parse_args()


# Load YAML config into a Python dictionary
def load_config(path):
    # Import yaml here so eval.py stays self-contained
    import yaml

    # Read and parse YAML
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Build a deterministic test loader
def make_test_loader(cfg, test_dir=None):
    # Pull image resolution from config
    img_size = cfg["data"]["img_size"]

    # Pull batch size from config
    batch_size = cfg["data"]["batch_size"]

    # Pull worker count from config
    num_workers = cfg["data"].get("num_workers", 2)

    # Define test transforms
    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    root = test_dir if test_dir is not None else os.path.join(FILE_PATH, "test")

    test_ds = ImageFolder(root, transform=test_tf)

    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return test_loader, test_ds, test_ds.classes


# Save a grid of misclassified images 
def save_misclassified_grid(records, class_names, out_path, max_items=25):
    records = records[:max_items]

    if len(records) == 0:
        return

    # Grid layout
    n = len(records)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    fig = plt.figure(figsize=(3 * cols, 3 * rows))

    # Plot each misclassified example
    for i, (path, y_true, y_pred, conf) in enumerate(records, start=1):
        # Create subplot for this example
        ax = fig.add_subplot(rows, cols, i)

        # Load the image and ensure RGB format
        img = Image.open(path).convert("RGB")
        ax.imshow(img)
        ax.axis("off")

        # Add a title showing true/predicted labels and confidence
        ax.set_title(
            f"T:{class_names[y_true]}\nP:{class_names[y_pred]} ({conf:.2f})",
            fontsize=8
        )

    fig.suptitle("Most Confident Misclassifications", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Run model on the test set and compute metrics + misclassification records
@torch.no_grad()
def evaluate(model, test_loader, test_ds, device):
    # Put model in eval mode for inference
    model.eval()

    # Store predictions and ground-truth labels
    all_preds = []
    all_targets = []

    # Store confidence for the predicted class (for sorting mistakes)
    all_confs = []

    # Loop through test batches
    for xb, yb in test_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)

        # Convert logits to predicted class indices
        preds = torch.argmax(logits, dim=1)

        # Convert logits to probabilities for confidence scores
        probs = torch.softmax(logits, dim=1)

        # Gather probability assigned to the chosen predicted class
        confs = probs.gather(1, preds.view(-1, 1)).squeeze(1)

        # Store CPU arrays for sklearn metrics
        all_preds.append(preds.cpu().numpy())
        all_targets.append(yb.cpu().numpy())
        all_confs.append(confs.cpu().numpy())

    # Concatenate all batches into one array
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    conf = np.concatenate(all_confs)

    # Compute test accuracy
    acc = float((y_pred == y_true).mean())

    # Build classification report string
    report_txt = classification_report(y_true, y_pred, zero_division=0)

    # Build misclassification and correct records
    wrong_idx = np.where(y_pred != y_true)[0]
    correct_idx = np.where(y_pred == y_true)[0]
    wrong_records = []
    correct_records = []
    for idx in wrong_idx:
        # Extract image path from dataset
        path, true_idx = test_ds.samples[idx]
        # Store true label, predicted label, and confidence
        wrong_records.append((path, int(true_idx), int(y_pred[idx]), float(conf[idx])))

    for idx in correct_idx:
        # Extract image path from dataset
        path, true_idx = test_ds.samples[idx]
        # Store true label, predicted label, and confidence
        correct_records.append((path, int(true_idx), int(y_pred[idx]), float(conf[idx])))

    # Sort mistakes by confidence (most confident wrong predictions first)
    wrong_records.sort(key=lambda t: t[3], reverse=True)
    correct_records.sort(key=lambda t: t[3], reverse=True)

    return acc, report_txt, wrong_records, correct_records


def main():
    args = parse_args()
    cfg = load_config(args.config)

    exp_name = cfg.get("experiment_name", os.path.splitext(os.path.basename(args.config))[0])

    out_dir = os.path.join("runs", exp_name, "eval")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_loader, test_ds, class_names = make_test_loader(cfg, test_dir=args.test_dir)

    num_classes = len(class_names)

    use_batchnorm = bool(cfg.get("training", {}).get("use_batchnorm", False))
    dropout = float(cfg.get("training", {}).get("dropout", 0.0))

    model = CNN(num_classes, use_batchnorm=use_batchnorm, dropout=dropout).to(device)

    # Load checkpoint to device (supports state_dict or dict wrapper)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)

    acc, report_txt, wrong_records, correct_records = evaluate(model, test_loader, test_ds, device)

    # Print summary metrics to console
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", report_txt)

    # Save misclassification grid plot
    save_misclassified_grid(wrong_records, class_names, os.path.join(out_dir, "misclassified.png"))
    save_misclassified_grid(correct_records, class_names, os.path.join(out_dir, "correct_class.png"))

    # Save JSON metrics summary for results table building
    metrics = {
        "experiment_name": exp_name,
        "config": args.config,
        "checkpoint": args.checkpoint,
        "test_accuracy": acc,
        "num_classes": num_classes,
        "random_baseline_accuracy": 1.0 / max(1, num_classes),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save classification report
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_txt)


if __name__ == "__main__":
    main()
