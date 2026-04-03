import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.base_dataset import AIGenDetDataset

class RobustWrapper(AIGenDetDataset):
    def __init__(self, shard_dir, is_training=True):
        super().__init__(shard_dir) 
        
        self.is_training = is_training
        
        TARGET_SIZE = 448
        
        if is_training:
            self.transform = A.Compose([
                A.RandomResizedCrop(size=(TARGET_SIZE, TARGET_SIZE), scale=(0.8, 1.0), p=1.0),
                
                A.ImageCompression(quality_range=(30, 90), p=0.5), 
                A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                A.GaussNoise(std_range=(0.0125, 0.0278), p=0.3),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.2), 
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(height=TARGET_SIZE, width=TARGET_SIZE),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])

    def __getitem__(self, idx):
        sample = super().__getitem__(idx) 
        image = sample['image'] 
        label = sample['label']
        
        image_np = np.array(image)
        
        if self.transform:
            augmented = self.transform(image=image_np)
            image = augmented['image']
            
        return image, float(label)