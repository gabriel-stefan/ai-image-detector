import os
import torch
import torch.nn as nn
import torchvision.transforms.functional as F
import timm
from src.base_model import BaseDeepFakeModel

class TTAWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        
    def forward(self, x):
        out1 = self.model(x)
        out2 = self.model(torch.flip(x, dims=[3]))
        return (out1 + out2) / 2

class Model(BaseDeepFakeModel):
    def __init__(self, device, model_data_dir):
        super().__init__(device)
        self.device = device
        
        self.models_info = [
            {
                "name": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
                "weight_file": "best_loss_eva02_large.pth",
                "size": 448,
                "ensemble_weight": 0.60
            },
            {
                "name": "convnext_xxlarge.clip_laion2b_soup_ft_in1k",
                "weight_file": "best_loss_convnext_xxl.pth",
                "size": 256,
                "ensemble_weight": 0.20
            },
            {
                "name": "beit_large_patch16_512.in22k_ft_in22k_in1k",
                "weight_file": "best_loss_beit_large.pth",
                "size": 512,
                "ensemble_weight": 0.20
            }
        ]
        
        self.ensemble = []
        
        for info in self.models_info:
            print(f"Loading {info['name']}")
            base_model = timm.create_model(info['name'], pretrained=False, num_classes=1)
            
            weight_path = os.path.join(model_data_dir, info['weight_file'])
            state_dict = torch.load(weight_path, map_location="cpu")
            
            clean_state_dict = {}
            for k, v in state_dict.items():
                new_key = k.replace("_orig_mod.", "")
                clean_state_dict[new_key] = v
                
            base_model.load_state_dict(clean_state_dict)
            
            model = TTAWrapper(base_model)
            model.to(self.device)
            model.eval()
            
            self.ensemble.append({
                "model": model,
                "size": info["size"],
                "weight": info["ensemble_weight"]
            })
            

    def predict(self, images: torch.Tensor) -> torch.Tensor:
        B = images.shape[0]
        final_scores = torch.zeros(B, device=self.device)
        
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        images_normalized = (images.to(self.device) - mean) / std
        
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                for config in self.ensemble:
                    resized_images = F.resize(images_normalized, [config["size"], config["size"]], antialias=True)
                    
                    logits = config["model"](resized_images)
                    
                    probs = torch.sigmoid(logits).squeeze(-1) 
                    
                    final_scores += probs * config["weight"]
                    
        return final_scores