import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from PIL import Image

data_dir = "data"
batch_size = 16
num_epochs = 5
use_pretrained = True
device = "cuda" if torch.cuda.is_available() else "cpu"

train_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tfms)
val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tfms)

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

idx_to_class = {v: k for k, v in train_ds.class_to_idx.items()}
print("Classes:", idx_to_class)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if use_pretrained else None)
for p in model.parameters():
    p.requires_grad = False
model.fc = nn.Linear(model.fc.in_features, 1)
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)

def train_one_epoch(epoch):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.float().unsqueeze(1).to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        preds = (torch.sigmoid(out) > 0.5).long()
        correct += (preds == labels.long()).sum().item()
        total += imgs.size(0)
    print(f"Epoch {epoch}: loss={total_loss/total:.4f}, acc={correct/total:.4f}")

def evaluate():
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.float().unsqueeze(1).to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.item() * imgs.size(0)
            preds = (torch.sigmoid(out) > 0.5).long()
            correct += (preds == labels.long()).sum().item()
            total += imgs.size(0)
    print(f"VAL: loss={total_loss/total:.4f}, acc={correct/total:.4f}")

for ep in range(1, num_epochs + 1):
    train_one_epoch(ep)
    evaluate()

def predict_image(path):
    model.eval()
    img = Image.open(path).convert("RGB")
    x = val_tfms(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = model(x)
        prob = torch.sigmoid(logit).item()
    label1 = idx_to_class[1] if 1 in idx_to_class else list(idx_to_class.values())[1]
    label0 = idx_to_class[0] if 0 in idx_to_class else list(idx_to_class.values())[0]
    pred = label1 if prob > 0.5 else label0
    print(f"Prediction: {pred} (p={prob:.3f})")
    return pred, prob


