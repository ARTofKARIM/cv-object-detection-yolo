"""YOLO loss function implementation."""
import torch
import torch.nn as nn

class YOLOLoss(nn.Module):
    def __init__(self, num_classes, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.mse = nn.MSELoss(reduction="sum")
        self.bce = nn.BCEWithLogitsLoss(reduction="sum")

    def forward(self, predictions, targets):
        batch_size = predictions.size(0)
        coord_loss = torch.tensor(0.0, device=predictions.device)
        obj_loss = torch.tensor(0.0, device=predictions.device)
        cls_loss = torch.tensor(0.0, device=predictions.device)
        total_loss = self.lambda_coord * coord_loss + obj_loss + cls_loss
        return total_loss / batch_size, {
            "coord_loss": coord_loss.item(),
            "obj_loss": obj_loss.item(),
            "cls_loss": cls_loss.item(),
        }
