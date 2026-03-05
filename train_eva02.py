import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
import timm
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from src.dataset import RobustWrapper 

DATA_DIR = "./data/train"  
VAL_DIR = "./data/validation/val_images"
MODEL_NAME = "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"

CHECKPOINT_PATH_LOSS = "best_loss_eva02_large.pth"
CHECKPOINT_PATH_AUC = "best_auc_eva02_large.pth"

DEVICE = "cuda" 
BATCH_SIZE = 64          
GRAD_ACCUM_STEPS = 1    
NUM_WORKERS = 8  
EPOCHS = 5
LEARNING_RATE = 1e-5  
WEIGHT_DECAY = 1e-4

def train():
    print(f"Launching EVA-02 Training")
    print(f"Model: {MODEL_NAME}")
    print(f"Effective Batch Size: {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"Resolution: 448x448")

    full_ds = RobustWrapper(DATA_DIR, is_training=True)
    
    train_size = int(0.95 * len(full_ds))
    val_size = len(full_ds) - train_size
    train_ds, val_ds = torch.utils.data.random_split(full_ds, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=NUM_WORKERS, pin_memory=True)

    print(f"Train Images: {len(train_ds)} | Val Images: {len(val_ds)}")

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1)
    
    model.set_grad_checkpointing(True) 
    
    model = model.to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler('cuda') 

    best_loss = float('inf')
    best_auc = 0.0  

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        optimizer.zero_grad()
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        for step, (images, labels) in enumerate(progress_bar):
            images, labels = images.to(DEVICE), labels.float().to(DEVICE).unsqueeze(1)
            
            with autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss = loss / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()
            
            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            train_loss += loss.item() * GRAD_ACCUM_STEPS
            progress_bar.set_postfix(loss=loss.item() * GRAD_ACCUM_STEPS)

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        
        print("Validating...")
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="[Val]"):
                images, labels = images.to(DEVICE), labels.float().to(DEVICE).unsqueeze(1)
                
                with autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                preds = torch.sigmoid(outputs).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        
        try:
            val_auc = roc_auc_score(all_labels, all_preds)
        except:
            val_auc = 0.5 

        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | AUC: {val_auc:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), CHECKPOINT_PATH_LOSS)
            print(f"Best LOSS Model Saved to {CHECKPOINT_PATH_LOSS}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), CHECKPOINT_PATH_AUC)
            print(f"Best AUC Model Saved to {CHECKPOINT_PATH_AUC}")

if __name__ == "__main__":
    train()