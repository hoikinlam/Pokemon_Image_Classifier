# eval.py
# Base evaluation
# Loads from checkpoint and evals on test set
# Computes test acc, confusion matrix, classification report
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
from models.cnn import CNN
import torch
import torch.nn as nn
from train import device, load_config
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    return parser.parse_args()

# test loader
def make_test_loader(cfg):
    img_size = cfg["data"]["img_size"]
    batch_size = cfg["data"]["batch_size"]

    transf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])
    test_ds = ImageFolder("small_data/small_test", transform=transf)

    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    return test_loader, test_ds.classes

# evaluation loop
@torch.no_grad()
def evaluate_on_test(model, test_loader, num_classes):
    model.eval()
    all_preds = []
    all_targets = []

    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        preds = logits.argmax(dim=1)

        all_preds.append(preds.cpu().numpy())
        all_targets.append(yb.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # Accuracy
    accuracy = (all_preds == all_targets).mean()
    print(f"Test Accuracy: {accuracy:.3f}")

    # Confusion Matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_targets, all_preds))

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(all_targets, all_preds, zero_division=0))

    # Random Trivial Baseline
    random_acc = 1.0 / num_classes
    print(f"Random baseline accuracy: {random_acc:.3f}")

def main():
    args = parse_args()
    cfg = load_config("configs/baseline.yaml")

    test_loader, classes = make_test_loader(cfg)
    num_classes = len(classes)

    print("Evaluating model...")
    model = CNN(num_classes).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    evaluate_on_test(model, test_loader, num_classes)

if __name__ == "__main__":
    main()