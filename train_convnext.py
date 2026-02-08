import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.amp import GradScaler, autocast 
import timm
from tqdm import tqdm
from sklearn.metrics import roc_auc_score  

torch.set_float32_matmul_precision('medium')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

torch.backends.cudnn.benchmark = True

DATA_DIR = "./data/train"
EPOCHS = 5
BATCH_SIZE = 32       
LR = 1e-4
NUM_WORKERS = 8      
PREFETCH_FACTOR = 2  
MODEL_NAME = 'convnext_large' 

sys.path.append(os.path.join(os.getcwd(), 'src'))
from dataset import RobustWrapper

def train():
    device = "cuda"

    print(f"Loading Data from: {DATA_DIR}")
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
        persistent_workers=True,
        prefetch_factor=PREFETCH_FACTOR 
    )
    
    val_loader = DataLoader(
        val_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=PREFETCH_FACTOR
    )

    print(f"Initializing {MODEL_NAME}")
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1).to(device)

    print("Compiling model with torch.compile()")
    model = torch.compile(model) 
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)
    
    scaler = GradScaler('cuda')

    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        for imgs, labels in loop:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True).float().view(-1, 1)
            
            optimizer.zero_grad()
            
            with autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        model.eval()
        val_loss = 0
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Validating..."):
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True).float().view(-1, 1)
                
                with autocast('cuda'):
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item()
                
                probs = torch.sigmoid(outputs)
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        
        predicted = [1 if p > 0.5 else 0 for p in all_probs]
        correct = sum([1 for p, l in zip(predicted, all_labels) if p == l])
        acc = 100 * correct / len(all_labels)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except:
            auc = 0.5 
            
        print(f"Epoch {epoch+1}: Loss: {avg_val_loss:.4f} | Acc: {acc:.2f}% | AUC: {auc:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            try:
                state_dict = model._orig_mod.state_dict() 
            except:
                state_dict = model.state_dict()
                
            torch.save(state_dict, "best_model_convnext.pth")
            print("Best Model Saved")
        
        scheduler.step(avg_val_loss)

if __name__ == "__main__":
    train()