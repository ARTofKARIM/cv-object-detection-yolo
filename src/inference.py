"""Inference pipeline for object detection."""
import cv2
import numpy as np
import torch
from src.nms import non_max_suppression, xywh_to_xyxy

class Detector:
    def __init__(self, model, class_names, input_size=(416, 416), conf_thresh=0.5, nms_thresh=0.4):
        self.model = model
        self.class_names = class_names
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.device = next(model.parameters()).device

    def preprocess(self, image):
        img = cv2.resize(image, self.input_size)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img).unsqueeze(0).to(self.device)

    def detect(self, image):
        h, w = image.shape[:2]
        input_tensor = self.preprocess(image)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_tensor)
        detections = self._decode_outputs(outputs, w, h)
        return non_max_suppression(detections, self.conf_thresh, self.nms_thresh)

    def _decode_outputs(self, outputs, orig_w, orig_h):
        all_dets = []
        for out in outputs:
            batch = out.cpu().numpy()
            all_dets.append(batch.reshape(-1, 5 + len(self.class_names)))
        if not all_dets:
            return np.array([])
        return np.concatenate(all_dets, axis=0) if all_dets else np.array([])

    def draw_detections(self, image, detections):
        colors = [(255,0,0),(0,255,0),(0,0,255),(255,255,0),(255,0,255),(0,255,255)]
        for det in detections:
            x1, y1, x2, y2 = map(int, det[:4])
            conf = det[4]
            cls_id = int(det[5]) if len(det) > 5 else 0
            color = colors[cls_id % len(colors)]
            label = f"{self.class_names[cls_id]}: {conf:.2f}" if cls_id < len(self.class_names) else f"obj: {conf:.2f}"
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return image
