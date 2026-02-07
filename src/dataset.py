import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from base_dataset import AIGenDetDataset

class RobustWrapper(AIGenDetDataset):
    def __init__(self, shard_dir, is_training=True):
        super().__init__(shard_dir) 
        
        self.is_training = is_training
        
        if is_training:
            self.transform = A.Compose([
                A.Resize(height=224, width=224),
                A.ImageCompression(quality_range=(30, 90), p=0.5), 
                
                A.GaussianBlur(blur_limit=(3, 7), p=0.3),

                A.GaussNoise(std_range=(0.0125, 0.0278), p=0.3),
                
                A.HorizontalFlip(p=0.5),
                
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(height=224, width=224),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])

    def __getitem__(self, idx):
        sample = super().__getitem__(idx) 
        image = sample['image'] # This is a PIL Image (Clean)
        label = sample['label']
        
        image_np = np.array(image)
        
        if self.transform:
            augmented = self.transform(image=image_np)
            image = augmented['image']
            
        return image, float(label)