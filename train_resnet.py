import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import timm
from tqdm import tqdm

DATA_DIR = "./data/train"
EPOCHS = 10
BATCH_SIZE = 128     
LR = 1e-4
NUM_WORKERS = 16     

sys.path.append(os.path.join(os.getcwd(), 'src'))
from dataset import RobustWrapper

def train():
    device = "cuda" 

    print(f"Loading: {DATA_DIR}")
    full_ds = RobustWrapper(DATA_DIR, is_training=True)
    
    val_size = int(len(full_ds) * 0.05)
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])
    
    print(f"Split: {train_size} Train | {val_size} Val")

    train_loader = DataLoader(
        train_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=True,          
        persistent_workers=True    
    )
    
    val_loader = DataLoader(
        val_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True
    )

    model = timm.create_model('resnet50', pretrained=True, num_classes=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device).float().view(-1, 1)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        model.eval()
        val_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Validating..."):
                imgs, labels = imgs.to(device), labels.to(device).float().view(-1, 1)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        avg_val_loss = val_loss / len(val_loader)
        acc = 100 * correct / total
        print(f"Epoch {epoch+1}: Val Loss: {avg_val_loss:.4f} | Val Acc: {acc:.2f}%")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), "best_model.pth")
            print("Best Model Saved")
        
        scheduler.step(avg_val_loss)

if __name__ == "__main__":
    train()