import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

class VGGFace2Dataset(Dataset):
    """
    Performance-optimized Dataset for VGGFace2.
    Loads images from a list file (e.g., test_list.txt).
    """
    def __init__(self, root_dir, list_file, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        with open(list_file, 'r') as f:
            # Lines are usually: n000001/0001_01.jpg
            self.img_infos = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(self.img_infos)} image paths from {list_file}")

    def __len__(self):
        return len(self.img_infos)

    def __getitem__(self, idx):
        rel_path = self.img_infos[idx]
        full_path = os.path.join(self.root_dir, rel_path)
        
        identity = rel_path.split('/')[0]
        
        try:
            # We use OpenCV for performance and consistent behavior with InsightFace
            img = cv2.imread(full_path)
            if img is None: raise ValueError(f"Failed to read {full_path}")
            
            # Return raw BGR image for InsightFace (it handles BGR/RGB internally usually, 
            # but standard InsightFace models expect BGR or RGB? app.get expects BGR (cv2 default))
            # We will NOT resize or normalize here.
            # We will return the numpy array. 
            # NOTE: If using batch_size > 1, this requires custom collate_fn if sizes differ.
            
        except Exception as e:
            print(f"Error loading {full_path}: {e}")
            # Return a blank small image
            img = np.zeros((112, 112, 3), dtype=np.uint8)

        return img, identity, rel_path
