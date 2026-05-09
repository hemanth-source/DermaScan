import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from ml.dataset import HAMDataset, get_transforms
from ml.model import SkinClassifier
from sklearn.metrics import accuracy_score
import argparse
from tqdm import tqdm

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    preds, trues = [], []
    for imgs, labels in tqdm(loader, leave=False):
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        pred = logits.argmax(dim=1).detach().cpu().numpy()
        preds.extend(pred.tolist())
        trues.extend(labels.detach().cpu().numpy().tolist())
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(trues, preds)
    return epoch_loss, epoch_acc

def eval_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    preds, trues = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            running_loss += loss.item() * imgs.size(0)
            pred = logits.argmax(dim=1).detach().cpu().numpy()
            preds.extend(pred.tolist())
            trues.extend(labels.detach().cpu().numpy().tolist())
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(trues, preds)
    return epoch_loss, epoch_acc

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = HAMDataset(csv_file=args.csv, img_dir=args.imgdir, transform=get_transforms(img_size=args.img_size, train=True))
    val_size = int(len(ds) * args.val_split)
    train_size = len(ds) - val_size
    train_ds, val_ds = random_split(ds, [train_size, val_size])

    train_ds.dataset.transform = get_transforms(img_size=args.img_size, train=True)
    val_ds.dataset.transform = get_transforms(img_size=args.img_size, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = SkinClassifier(backbone_name=args.backbone, num_classes=7, pretrained=True, patch_size=(args.patch_h, args.patch_w))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5, verbose=True)

    best_val_acc = 0.0
    os.makedirs(args.save_dir, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        print(f"Train loss {train_loss:.4f} acc {train_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}")
        scheduler.step(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(args.save_dir, "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_acc': val_acc
            }, save_path)
            print("Saved best model:", save_path)
    print("Training complete. Best val acc:", best_val_acc)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="path to HAM10000 metadata csv")
    parser.add_argument("--imgdir", type=str, required=True, help="path to images directory")
    parser.add_argument("--save_dir", type=str, default="../saved_models")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val_split", type=float, default=0.15)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--backbone", type=str, default="convnext_base")
    parser.add_argument("--patch_h", type=int, default=7)
    parser.add_argument("--patch_w", type=int, default=7)
    args = parser.parse_args()
    main(args)
