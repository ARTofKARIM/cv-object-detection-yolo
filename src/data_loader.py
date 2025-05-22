"""Data loading for YOLO object detection."""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class YOLODataset(Dataset):
    def __init__(self, image_dir, label_dir, input_size=(416, 416), augment=False):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.input_size = input_size
        self.augment = augment
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        image = cv2.resize(image, self.input_size)
        image = image.astype(np.float32) / 255.0
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(self.label_dir, label_name)
        boxes = self._load_labels(label_path, w, h)
        if self.augment:
            image, boxes = self._augment(image, boxes)
        image = torch.from_numpy(image).permute(2, 0, 1)
        return image, boxes

    def _load_labels(self, path, orig_w, orig_h):
        boxes = []
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    parts = line.strip().split()
                    cls = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    boxes.append([cls, cx, cy, bw, bh])
        return np.array(boxes) if boxes else np.zeros((0, 5))

    def _augment(self, image, boxes):
        if np.random.random() > 0.5:
            image = np.fliplr(image).copy()
            if len(boxes) > 0:
                boxes[:, 1] = 1.0 - boxes[:, 1]
        return image, boxes

def create_dataloader(image_dir, label_dir, batch_size=16, input_size=(416, 416), augment=False):
    dataset = YOLODataset(image_dir, os.path.join(os.path.dirname(image_dir), "labels"),
                           input_size, augment)
    return DataLoader(dataset, batch_size=batch_size, shuffle=augment, num_workers=2,
                      collate_fn=lambda b: tuple(zip(*b)))
