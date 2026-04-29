"""
train_model.py
EfficientNet-B4 — Transfer Learning
Optimized for RTX 3050 Ti + Windows
"""

import os
import io
import random
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.datasets.folder import default_loader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler
from efficientnet_pytorch import EfficientNet
from sklearn.metrics import roc_auc_score
from PIL import Image
from tqdm import tqdm

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATASET_DIR  = r"C:\Users\Dattaprasad\Downloads\image_forgery_detection\final_dataset"
MODEL_SAVE   = r"C:\Users\Dattaprasad\Downloads\image_forgery_detection\models\efficientnet_b4_best.pth"
HISTORY_SAVE = r"C:\Users\Dattaprasad\Downloads\image_forgery_detection\models\training_history.json"
IMG_SIZE     = 224
BATCH_SIZE   = 48
EPOCHS_P1    = 5
EPOCHS_P2    = 5
LR_P1        = 3e-4
LR_P2        = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT      = 0.3
PATIENCE     = 3
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ──────────────────────────────────────────────────────────────────────────────


# ─── CUSTOM TRANSFORMS ────────────────────────────────────────────────────────
class ConvertToRGB:
    def __call__(self, img):
        return img.convert("RGB")


class JPEGCompress:
    def __call__(self, img):
        quality = random.randint(50, 90)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).copy()


class AddGaussianNoise:
    def __call__(self, tensor):
        return torch.clamp(tensor + torch.randn_like(tensor) * 0.01, 0, 1)


# ─── SAFE IMAGE LOADER ────────────────────────────────────────────────────────
def safe_loader(path):
    """Handles corrupt images gracefully by returning a blank placeholder image."""
    try:
        img = default_loader(path)
        return img
    except Exception:
        return Image.new("RGB", (224, 224), (128, 128, 128))


# ─── AUGMENTATION ─────────────────────────────────────────────────────────────
def get_transforms(split="train"):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    if split == "train":
        return transforms.Compose([
            ConvertToRGB(),
            transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2,
                saturation=0.2, hue=0.05
            ),
            transforms.RandomApply([JPEGCompress()], p=0.5),
            transforms.ToTensor(),
            AddGaussianNoise(),
            normalize,
        ])
    else:
        return transforms.Compose([
            ConvertToRGB(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            normalize,
        ])


# ─── MODEL ────────────────────────────────────────────────────────────────────
def build_model(dropout=DROPOUT, pretrained=True):
    if pretrained:
        model = EfficientNet.from_pretrained('efficientnet-b4')
    else:
        model = EfficientNet.from_name('efficientnet-b4')

    in_features = model._fc.in_features
    model._fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(dropout / 2),
        nn.Linear(256, 2)
    )
    return model.to(DEVICE)


def freeze_backbone(model):
    for name, param in model.named_parameters():
        if "_fc" not in name:
            param.requires_grad = False


def unfreeze_last_blocks(model, n_blocks=4):
    for block in list(model._blocks)[-n_blocks:]:
        for param in block.parameters():
            param.requires_grad = True
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.requires_grad_(True)


# ─── EARLY STOPPING ───────────────────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=3, min_delta=1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_loss  = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


# ─── TRAIN EPOCH ──────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="  Training", leave=False, ncols=90)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        with autocast("cuda"):
            outputs = model(imgs)
            loss    = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * imgs.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         acc=f"{correct/total:.3f}")
    return total_loss / total, correct / total


# ─── EVAL EPOCH ───────────────────────────────────────────────────────────────
def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []
    pbar = tqdm(loader, desc="  Validating", leave=False, ncols=90)
    with torch.no_grad():
        for imgs, labels in pbar:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            with autocast("cuda"):
                outputs = model(imgs)
                loss    = criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            probs   = torch.softmax(outputs, dim=1)[:, 1]
            preds   = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            pbar.set_postfix(loss=f"{loss.item():.4f}",
                             acc=f"{correct/total:.3f}")

    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
    return total_loss / total, correct / total, auc


# ─── MAIN TRAINING ────────────────────────────────────────────────────────────
def run_training():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()

    print(f"Device : {DEVICE}")
    print(f"GPU    : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    os.makedirs(os.path.dirname(MODEL_SAVE), exist_ok=True)

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = datasets.ImageFolder(
        os.path.join(DATASET_DIR, "train"),
        transform=get_transforms("train"),
        loader=safe_loader
    )
    val_ds = datasets.ImageFolder(
        os.path.join(DATASET_DIR, "val"),
        transform=get_transforms("val"),
        loader=safe_loader
    )

    print(f"Train  : {len(train_ds)} images")
    print(f"Val    : {len(val_ds)} images")
    print(f"Classes: {train_ds.class_to_idx}")

    # ── Class weights ─────────────────────────────────────────────────────────
    class_counts  = np.bincount(train_ds.targets)
    class_weights = torch.FloatTensor(
        1.0 / class_counts * class_counts.sum() / 2
    ).to(DEVICE)
    print(f"Class weights: {class_weights.cpu().numpy()}")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model     = build_model()
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler    = GradScaler("cuda")
    es        = EarlyStopping(patience=PATIENCE)
    best_auc  = 0.0
    history   = []

    # ── PHASE 1 ───────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  PHASE 1: Classifier head only (backbone frozen)")
    print("="*55)
    freeze_backbone(model)
    print(f"  Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_P1, weight_decay=WEIGHT_DECAY
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS_P1)

    for epoch in range(1, EPOCHS_P1 + 1):
        print(f"\n  [P1] Epoch {epoch}/{EPOCHS_P1}")
        tr_loss, tr_acc         = train_epoch(model, train_loader, optimizer, criterion, scaler)
        vl_loss, vl_acc, vl_auc = eval_epoch(model, val_loader, criterion)
        scheduler.step()
        print(f"  tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
              f"val_loss={vl_loss:.4f} val_acc={vl_acc:.3f} AUC={vl_auc:.3f}")

    # ── PHASE 2 ───────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  PHASE 2: Fine-tuning last 2 blocks")
    print("="*55)
    unfreeze_last_blocks(model, n_blocks=2)
    print(f"  Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_P2, weight_decay=WEIGHT_DECAY
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS_P2)

    for epoch in range(1, EPOCHS_P2 + 1):
        print(f"\n  [P2] Epoch {epoch}/{EPOCHS_P2}")
        tr_loss, tr_acc         = train_epoch(model, train_loader, optimizer, criterion, scaler)
        vl_loss, vl_acc, vl_auc = eval_epoch(model, val_loader, criterion)
        scheduler.step()
        history.append({
            "epoch":   epoch,
            "tr_loss": round(tr_loss, 4), "tr_acc": round(tr_acc, 4),
            "vl_loss": round(vl_loss, 4), "vl_acc": round(vl_acc, 4),
            "vl_auc":  round(vl_auc,  4)
        })
        print(f"  tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
              f"val_loss={vl_loss:.4f} val_acc={vl_acc:.3f} AUC={vl_auc:.3f}")

        if vl_auc > best_auc:
            best_auc = vl_auc
            torch.save(model.state_dict(), MODEL_SAVE)
            print(f"  ✓ Best model saved (AUC={best_auc:.4f})")

        es(vl_loss)
        if es.early_stop:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    # ── Save history ──────────────────────────────────────────────────────────
    with open(HISTORY_SAVE, "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "="*55)
    print(f"  Training COMPLETE!")
    print(f"  Best Val AUC : {best_auc:.4f}")
    print(f"  Model saved  : {MODEL_SAVE}")
    print("="*55)


if __name__ == "__main__":
    run_training()