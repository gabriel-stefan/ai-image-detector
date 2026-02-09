import os
import torch
import torch.nn as nn
import pandas as pd
import timm
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
from torch.amp import autocast 

DATA_DIR = "./data/validation/val_images" 
MODEL_PATH = "./trained_models/best_model_swin_large.pth"   
MODEL_NAME = "convnext_large"             
OUTPUT_FILE = "submission.csv" 
BATCH_SIZE = 32                         
IMAGE_SIZE = 384                     
DEVICE = "cuda"

class TTAWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        
    def forward(self, x):
        out1 = self.model(x)
        
        out2 = self.model(torch.flip(x, dims=[3]))
        
        return (out1 + out2) / 2
    
class ValidationDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.image_files = sorted([f for f in os.listdir(root_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        self.transform = T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)), 
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, img_name

def main():
    print(f"Data: {DATA_DIR} | Model: {MODEL_NAME} (with TTA) | Size: {IMAGE_SIZE}")

    base_model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
    
    try:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod."):
                new_state_dict[k[10:]] = v 
            else:
                new_state_dict[k] = v
                
        base_model.load_state_dict(new_state_dict)
        print("Weights loaded successfully.")
    except Exception as e:
        print(f"Error loading weights: {e}")
        return

    model = TTAWrapper(base_model)
    
    model.to(DEVICE)
    model.eval() 

    val_ds = ValidationDataset(DATA_DIR)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)
    
    print(f"Found {len(val_ds)} images.")

    results = []

    with torch.no_grad(): 
        for images, filenames in tqdm(val_loader, desc="Predicting (TTA)"):
            images = images.to(DEVICE)
            
            with autocast('cuda'):
                logits = model(images) 
                probs = torch.sigmoid(logits)
            
            probs = probs.float().cpu().numpy().flatten()
            
            for name, score in zip(filenames, probs):
                results.append({"image": name, "score": float(score)})

    df = pd.DataFrame(results)
    df = df[['image', 'score']]
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Submission saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()