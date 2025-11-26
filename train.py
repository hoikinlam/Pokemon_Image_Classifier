# train.py
# dataloading & preprocessing

from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
from models.cnn import CNN
import torch
import torch.nn as nn

assert torch.cuda.is_available(), "GPU not available. Enable a GPU runtime (cuda) and rerun."
device = torch.device("cuda")

# global variables - for hypertuning
batch_size = 64
img_size = 32

# Dataloaders
def make_loaders():
    # Note: Look into augmentations?
    transf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])

    train_ds = ImageFolder("data_split/train", transform = transf)
    val_ds = ImageFolder("data_split/val", transform = transf)
    test_ds = ImageFolder("data_split/test", transform = transf)
    # Note: try inc num_workers for more cpu
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, test_loader, train_ds.classes

# Train
from dataclasses import dataclass
# Note: separate config file?
@dataclass
class TrainConfig:
    epochs: int = 6
    lr: float = 1e-3

def accuracy_from_logits(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

def fit(model, train_loader, val_loader, cfg: TrainConfig):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    train_losses, val_losses, val_accs = [], [], []

    # Training Loops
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
        
        val_loss /= val_total
        val_acc = val_correct / val_total

        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"Epoch {ep}/{cfg.epochs} "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}")
        
    return {
        'train_losses': train_losses,
        'val_loss': val_losses[-1],
        'val_acc': val_accs[-1]
    }

@torch.no_grad()
def evaluate_on_test(model, test_loader):
    model.eval()
    correct = 0
    total = 0

    for xb, yb in test_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += xb.size(0)

    test_acc = correct / total
    print(f"Test Accuracy: {test_acc:.3f}")
    return test_acc


# main
train_loader, val_loader, test_loader, classes = make_loaders()
