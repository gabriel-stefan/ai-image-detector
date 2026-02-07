import os
import torch
import pandas as pd
import timm
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T

DATA_DIR = "./data/validation/val_images" 
MODEL_PATH = "best_model.pth"
MODEL_NAME = "resnet50"
OUTPUT_FILE = "submission.csv"
BATCH_SIZE = 128  
DEVICE = "cuda"

class ValidationDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.image_files = sorted([f for f in os.listdir(root_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        self.transform = T.Compose([
            T.Resize((224, 224)),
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
    print(f"Data: {DATA_DIR} | Model: {MODEL_NAME}")

    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
    
    try:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        print("Weights loaded successfully.")
    except Exception as e:
        print(f"Error loading weights: {e}")
        return

    model.to(DEVICE)
    model.eval() 

    val_ds = ValidationDataset(DATA_DIR)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)
    
    print(f"Found {len(val_ds)} images.")

    results = []

    with torch.no_grad(): 
        for images, filenames in tqdm(val_loader, desc="Predicting"):
            images = images.to(DEVICE)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            
            for name, score in zip(filenames, probs):
                results.append({"image": name, "score": float(score)})

    df = pd.DataFrame(results)
    df = df[['image', 'score']]
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Submission saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()