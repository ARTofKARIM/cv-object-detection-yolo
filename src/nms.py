"""Non-Maximum Suppression for object detection."""
import numpy as np
import torch

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / (union + 1e-8)

def non_max_suppression(detections, conf_threshold=0.5, nms_threshold=0.4):
    if len(detections) == 0:
        return []
    scores = detections[:, 4]
    mask = scores > conf_threshold
    detections = detections[mask]
    if len(detections) == 0:
        return []
    indices = np.argsort(-detections[:, 4])
    detections = detections[indices]
    keep = []
    while len(detections) > 0:
        keep.append(detections[0])
        if len(detections) == 1:
            break
        ious = np.array([compute_iou(detections[0, :4], d[:4]) for d in detections[1:]])
        mask = ious < nms_threshold
        detections = detections[1:][mask]
    return np.array(keep)

def xywh_to_xyxy(boxes):
    result = np.zeros_like(boxes)
    result[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    result[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    result[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    result[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return result
