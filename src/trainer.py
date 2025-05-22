"""Training loop for YOLO detector."""
import torch
from tqdm import tqdm

class YOLOTrainer:
    def __init__(self, model, optimizer, loss_fn, device="cpu"):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        for images, targets in tqdm(dataloader, desc="Training"):
            images = torch.stack(images).to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss, _ = self.loss_fn(outputs[0], targets)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)

    def save_checkpoint(self, path, epoch):
        torch.save({"epoch": epoch, "model_state": self.model.state_dict(),
                     "optimizer_state": self.optimizer.state_dict()}, path)
