import pandas as pd 
import os
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image 
import torch

class AIGenDetDataset(Dataset):
    def __init__(self, shard_dir, shard_nums=None):
        """ 
        Example dataset class for NTIRE 2026 Robust AI-generated Image Detection In The Wild challenge.
        """
        self.shard_root_dir = shard_dir
        if shard_nums is None:
            self.shard_dirs = [os.path.join(shard_dir, f'shard_{i}') for i in range(0,6)]
        else:
            self.shard_dirs = [os.path.join(shard_dir, f'shard_{i}') for i in shard_nums]
        self.shard_dirs = [x for x in self.shard_dirs if os.path.isdir(x)]
        label_dfs = [pd.read_csv(os.path.join(x, 'labels.csv'), index_col=0) for x in self.shard_dirs]
        self.label_df = pd.DataFrame(columns=['image_name', 'label', 'shard_name'])
        for idx, ldf in enumerate(label_dfs):
            ldf['shard_name'] = Path(self.shard_dirs[idx]).name
            self.label_df = pd.concat([self.label_df, ldf], ignore_index=True)
        print(f'Found {len(self.shard_dirs)} shards, {len(self.label_df)} images in total.')

    def __len__(self):
        return len(self.label_df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_path = os.path.join(self.shard_root_dir,
                                self.label_df.loc[idx, 'shard_name'], 'images', self.label_df.loc[idx, 'image_name'])
        image = Image.open(img_path)
        label = self.label_df.loc[idx, 'label']
        sample = {'image': image, 'label': label}
        return sample