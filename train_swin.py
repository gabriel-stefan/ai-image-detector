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

# --- 🚀 SPEED & MEMORY OPTIMIZATIONS ---
# Enable TensorFloat-32 (Crucial for 3090/4090 speed)
torch.set_float32_matmul_precision('medium')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# --- ⚙️ CONFIGURATION FOR SWIN-LARGE ---
# 1. The Model: Trained on ImageNet-22k, fine-tuned on 1k. Strongest visual learner.
MODEL_NAME = 'swin_large_patch4_window12_384.ms_in22k_ft_in1k'

# 2. VRAM Management:
# Swin-Large is HUGE. We use a tiny physical batch size (8) 
# but accumulate gradients to simulate a large batch size (32).
BATCH_SIZE = 16          # Fits in 24GB VRAM
ACCUM_STEPS = 2         # 8 * 4 = 32 Effective Batch Size
IMAGE_SIZE = 384        # Swin requires strict 384x384

# 3. Training Hyperparameters
EPOCHS = 5
LR = 2e-5               # Lower LR is better for large transformers (prevents collapse)
NUM_WORKERS = 8      
PREFETCH_FACTOR = 2  
DATA_DIR = "./data/train"
SAVE_NAME = "best_model_swin_large.pth"

# --- DATASET IMPORT ---
sys.path.append(os.path.join(os.getcwd(), 'src'))
from dataset import RobustWrapper

def train():
    device = "cuda"

    print(f"🚀 Loading Data from: {DATA_DIR}")
    # Note: Ensure your RobustWrapper resizes images to 384x384!
    full_ds = RobustWrapper(DATA_DIR, is_training=True)
    
    val_size = int(len(full_ds) * 0.05)
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])
    
    print(f"📊 Split: {train_size} Train | {val_size} Val")
    print(f"⚙️  Config: Batch {BATCH_SIZE} | Accumulation {ACCUM_STEPS} | Effective Batch {BATCH_SIZE * ACCUM_STEPS}")

    train_loader = DataLoader(
        train_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=True,          
        persistent_workers=True,
        prefetch_factor=PREFETCH_FACTOR,
        drop_last=True # Important for consistent batch sizes in accumulation
    )
    
    val_loader = DataLoader(
        val_ds, 
        batch_size=BATCH_SIZE, # Keep validation batch small too for safety
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=PREFETCH_FACTOR
    )

    print(f"🧠 Initializing {MODEL_NAME}...")
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1).to(device)

    print("⚡ Compiling model with torch.compile() (This takes ~1 min at start)...")
    model = torch.compile(model) 
    
    criterion = nn.BCEWithLogitsLoss()
    # AdamW is mandatory for Transformers (handles weight decay correctly)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)
    
    scaler = GradScaler('cuda')

    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        optimizer.zero_grad() # Initialize gradients once
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        for i, (imgs, labels) in enumerate(loop):
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True).float().view(-1, 1)
            
            # --- GRADIENT ACCUMULATION LOOP ---
            with autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                
                # Normalize loss by accumulation steps
                loss = loss / ACCUM_STEPS 
            
            # Backward pass (accumulates gradients)
            scaler.scale(loss).backward()
            
            # Only step optimizer every N batches
            if (i + 1) % ACCUM_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            # ----------------------------------
            
            # Multiply loss back for display purposes
            train_loss += loss.item() * ACCUM_STEPS
            loop.set_postfix(loss=loss.item() * ACCUM_STEPS)

        # Validation Loop
        model.eval()
        val_loss = 0
        all_labels = []
        all_probs = []
        
        print("🔍 Validating...")
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Val"):
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True).float().view(-1, 1)
                
                with autocast('cuda'):
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item()
                
                probs = torch.sigmoid(outputs)
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        
        # Metrics
        predicted = [1 if p > 0.5 else 0 for p in all_probs]
        correct = sum([1 for p, l in zip(predicted, all_labels) if p == l])
        acc = 100 * correct / len(all_labels)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except:
            auc = 0.5 
            
        print(f"📉 Epoch {epoch+1}: Loss: {avg_val_loss:.4f} | Acc: {acc:.2f}% | AUC: {auc:.4f}")

        # --- SAVE LOGIC ---
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            
            # Extract clean state dict (remove compile wrapper)
            try:
                state_dict = model._orig_mod.state_dict() 
            except AttributeError:
                state_dict = model.state_dict()
                
            torch.save(state_dict, SAVE_NAME)
            print(f"⭐ Best Model Saved to {SAVE_NAME}")
        
        scheduler.step(avg_val_loss)

if __name__ == "__main__":
    train()