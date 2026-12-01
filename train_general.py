# -*- coding: utf-8 -*-
"""Train RDPA-Net on the five-class Pandora18K painting style subset."""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import RDPANet

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(ROOT, "data", "Pandora18K_5class")
CLASSES = [
    "02_Early_Renaissance",
    "08_Realism",
    "09_Impressionism",
    "14_Cubism",
    "16_AbstractArt",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_split(targets, ratios, seed):
    """Class-stratified train/val/test split."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for i, t in enumerate(targets):
        by_class[t].append(i)
    tr, va, te = [], [], []
    for idxs in by_class.values():
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = int(round(n * ratios[0]))
        n_va = int(round(n * ratios[1]))
        tr += idxs[:n_tr]
        va += idxs[n_tr:n_tr + n_va]
        te += idxs[n_tr + n_va:]
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)
    return tr, va, te


class IndexedDS(torch.utils.data.Dataset):
    def __init__(self, paths, targets, idxs, tf):
        self.paths, self.targets, self.idxs, self.tf = paths, targets, idxs, tf

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        i = self.idxs[k]
        from PIL import Image
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.targets[i]


def load_mobilenetv1_pretrained(model, verbose=True):
    """Load ImageNet MobileNetV1 weights into the RDPA-Net backbone."""
    import timm
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    tv = timm.create_model("mobilenetv1_100.ra4_e3600_r224_in1k",
                           pretrained=True, num_classes=0)

    def copy_bn(dst, src):
        dst.weight.data.copy_(src.weight.data)
        dst.bias.data.copy_(src.bias.data)
        dst.running_mean.copy_(src.running_mean)
        dst.running_var.copy_(src.running_var)
        dst.num_batches_tracked.copy_(src.num_batches_tracked)

    units = [u for stage in tv.blocks for u in stage]
    sm = model.model
    sm[0][0].weight.data.copy_(tv.conv_stem.weight.data)
    copy_bn(sm[0][1], tv.bn1)

    for j, unit in enumerate(units, start=1):
        blk = sm[j]
        cd = blk[0] if len(blk) == 2 else blk
        cd[0].weight.data.copy_(unit.conv_dw.weight.data)
        copy_bn(cd[1], unit.bn1)
        cd[3].weight.data.copy_(unit.conv_pw.weight.data)
        copy_bn(cd[4], unit.bn2)

    if verbose:
        print(f"Loaded ImageNet weights: stem + {len(units)} depthwise blocks "
              f"(attention modules and classifier remain randomly initialized)")
    return model


def build_transforms(img_size=320, eval_resize=None, crop_min=0.6,
                     hflip=True, rotation=10, jitter=0.3, erase_p=0.25):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if eval_resize is None:
        eval_resize = img_size

    ops = [transforms.RandomResizedCrop(img_size, scale=(crop_min, 1.0))]
    if hflip:
        ops.append(transforms.RandomHorizontalFlip())
    if rotation and rotation > 0:
        ops.append(transforms.RandomRotation(rotation))
    ops.append(transforms.ColorJitter(brightness=jitter, contrast=jitter,
                                      saturation=jitter))
    ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if erase_p and erase_p > 0:
        ops.append(transforms.RandomErasing(p=erase_p))

    train_tf = transforms.Compose(ops)
    eval_tf = transforms.Compose([
        transforms.Resize(eval_resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def mixup_batch(x, y, alpha):
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def autocast_ctx(enabled):
    try:
        return torch.amp.autocast("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.autocast(enabled=enabled)


def progress(iterable, desc, enabled):
    return tqdm(iterable, desc=desc, leave=False) if enabled else iterable


def build_split(data_dir, split_file, seed):
    full = datasets.ImageFolder(data_dir)
    paired = sorted(zip(full.samples, full.targets), key=lambda x: x[0][0])
    full.samples = [p for p, _ in paired]
    full.targets = [t for _, t in paired]

    all_classes = full.classes
    keep = [c for c in all_classes if c in CLASSES]
    if keep != CLASSES:
        raise ValueError(f"Expected classes {CLASSES}, found {all_classes}")
    keep_idx = {all_classes.index(c): i for i, c in enumerate(keep)}
    samples = [(p, keep_idx[t]) for p, t in full.samples if t in keep_idx]
    paths = [p for p, _ in samples]
    targets = [t for _, t in samples]

    if split_file:
        split_of = {}
        with open(split_file, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                p = row["path"]
                if not os.path.isabs(p):
                    p = os.path.join(data_dir, p)
                split_of[os.path.normcase(os.path.abspath(p))] = row["split"].strip().lower()
        tr, va, te = [], [], []
        missing = 0
        for i, p in enumerate(paths):
            s = split_of.get(os.path.normcase(os.path.abspath(p)))
            if s == "train":
                tr.append(i)
            elif s == "val":
                va.append(i)
            elif s == "test":
                te.append(i)
            else:
                missing += 1
        if missing:
            print(f"Warning: {missing} images are not listed in {split_file}; ignored.")
    else:
        tr, va, te = stratified_split(targets, [0.6, 0.2, 0.2], seed)

    return keep, paths, targets, tr, va, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA, help="five-class ImageFolder root")
    ap.add_argument("--split-file", default=None, help="CSV with columns path,split")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "rdpa_pandora18k"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--test-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="learning rate for attention modules and classifier")
    ap.add_argument("--lr-backbone", type=float, default=1e-5,
                    help="learning rate for the pretrained MobileNetV1 backbone")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--mixup", type=float, default=0.2)
    ap.add_argument("--no-hflip", action="store_true")
    ap.add_argument("--gamma-init", type=float, default=0.1)
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--eval-resize", type=int, default=None)
    ap.add_argument("--crop-min", type=float, default=0.6)
    ap.add_argument("--rotation", type=float, default=10)
    ap.add_argument("--erase-p", type=float, default=0.25)
    ap.add_argument("--jitter", type=float, default=0.3)
    ap.add_argument("--pretrained", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        raise FileNotFoundError(f"Dataset directory not found: {args.data}")

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    keep, paths, targets, tr_idx, va_idx, te_idx = build_split(
        args.data, args.split_file, args.seed
    )
    print(f"Classes: {keep}")
    print(f"Split: train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}")
    print(f"Device: {device}")

    train_tf, eval_tf = build_transforms(
        img_size=args.img_size,
        eval_resize=args.eval_resize,
        crop_min=args.crop_min,
        hflip=not args.no_hflip,
        rotation=args.rotation,
        jitter=args.jitter,
        erase_p=args.erase_p,
    )

    ds_tr = IndexedDS(paths, targets, tr_idx, train_tf)
    ds_va = IndexedDS(paths, targets, va_idx, eval_tf)
    ds_te = IndexedDS(paths, targets, te_idx, eval_tf)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False,
                       num_workers=args.num_workers, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=args.test_batch_size, shuffle=False,
                       num_workers=args.num_workers, pin_memory=True)

    model = RDPANet(
        num_classes=len(keep),
        label_smoothing=args.label_smoothing,
        dropout=args.dropout,
        gamma_init=args.gamma_init,
    ).to(device)
    if args.pretrained:
        model = load_mobilenetv1_pretrained(model)

    n_param = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_param:,}")

    backbone, attention, head = [], [], []
    for name, p in model.named_parameters():
        if any(k in name for k in ("shuffle_att", "cbam", "alpha", "beta", "gamma")):
            attention.append(p)
        elif name.startswith("fc"):
            head.append(p)
        else:
            backbone.append(p)

    optimizer = optim.AdamW([
        {"params": backbone, "lr": args.lr_backbone},
        {"params": attention, "lr": args.lr},
        {"params": head, "lr": args.lr},
    ], weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    use_amp = (device.type == "cuda") and not args.no_amp
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history = []
    best_acc, best_epoch, no_improve = 0.0, 0, 0
    ckpt_path = os.path.join(args.out, "best_model.pth")
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for x, y in progress(dl_tr, f"Epoch {epoch + 1}/{args.epochs}", args.progress):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if args.mixup and args.mixup > 0:
                xm, ya, yb, lam = mixup_batch(x, y, args.mixup)
                with autocast_ctx(use_amp):
                    out = model(xm)
                    loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
            else:
                with autocast_ctx(use_amp):
                    out = model(x)
                    loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

        lr_now = optimizer.param_groups[1]["lr"]
        scheduler.step()
        train_loss, train_acc = total_loss / len(dl_tr), 100 * correct / total

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with autocast_ctx(use_amp):
                    out = model(x)
                    loss = criterion(out, y)
                val_loss += loss.item()
                val_correct += (out.argmax(1) == y).sum().item()
                val_total += y.size(0)
        val_loss, val_acc = val_loss / len(dl_va), 100 * val_correct / val_total

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": lr_now,
        })
        print(f"Epoch {epoch + 1:3d} | train {train_loss:.4f}/{train_acc:.2f}% | "
              f"val {val_loss:.4f}/{val_acc:.2f}% | lr {lr_now:.2e}",
              flush=True)

        if val_acc > best_acc:
            best_acc, best_epoch, no_improve = val_acc, epoch + 1, 0
            torch.save({
                "model_state": model.state_dict(),
                "classes": keep,
                "epoch": epoch + 1,
                "val_acc": val_acc,
            }, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    train_time = time.time() - t0
    print(f"Training finished in {train_time / 60:.1f} min; best val acc {best_acc:.2f}%")

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl_te:
            x = x.to(device, non_blocking=True)
            with autocast_ctx(use_amp):
                out = model(x)
            ps += out.argmax(1).cpu().tolist()
            ys += y.tolist()

    from sklearn.metrics import (
        accuracy_score, classification_report, f1_score,
        precision_recall_fscore_support,
    )
    acc = accuracy_score(ys, ps)
    macro_f1 = f1_score(ys, ps, average="macro")
    weighted_f1 = f1_score(ys, ps, average="weighted")
    precision, recall, f1, support = precision_recall_fscore_support(
        ys, ps, labels=list(range(len(keep))), zero_division=0
    )
    report = classification_report(ys, ps, target_names=keep, digits=4, zero_division=0)

    print(f"\nTest accuracy: {acc * 100:.2f}%")
    print(f"Test macro-F1: {macro_f1 * 100:.2f}%")
    print(report)

    with open(os.path.join(args.out, "history.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    with open(os.path.join(args.out, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Dataset: Pandora18K five-class subset\n")
        f.write(f"Classes: {keep}\n")
        f.write(f"Split file: {args.split_file}\n")
        f.write(f"Parameters: {n_param:,}\n")
        f.write(f"Training time: {train_time / 60:.1f} min\n\n")
        f.write(f"Accuracy={acc * 100:.2f}%  Macro-F1={macro_f1 * 100:.2f}%  "
                f"Weighted-F1={weighted_f1 * 100:.2f}%\n\n")
        f.write(report)

    results = {
        "name": "RDPA-Net",
        "classes": keep,
        "n_classes": len(keep),
        "dropout": args.dropout,
        "mixup": args.mixup,
        "hflip": not args.no_hflip,
        "rotation": args.rotation,
        "erase_p": args.erase_p,
        "jitter": args.jitter,
        "pretrained": args.pretrained,
        "img_size": args.img_size,
        "label_smoothing": args.label_smoothing,
        "gamma_init": args.gamma_init,
        "n_total": len(paths),
        "n_train": len(tr_idx),
        "n_val": len(va_idx),
        "n_test": len(te_idx),
        "split_file": args.split_file,
        "seed": args.seed,
        "params": n_param,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_acc": best_acc,
        "test_acc": acc * 100,
        "macro_f1": macro_f1 * 100,
        "weighted_f1": weighted_f1 * 100,
        "per_class": {
            keep[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(keep))
        },
        "train_time_min": train_time / 60,
    }
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved to: {args.out}")


if __name__ == "__main__":
    main()
