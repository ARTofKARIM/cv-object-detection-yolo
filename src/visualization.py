"""Visualization for object detection results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

class DetectionVisualizer:
    def __init__(self, output_dir="results/"):
        self.output_dir = output_dir

    def plot_detections(self, image, detections, class_names, save_path=None):
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(image)
        colors = plt.cm.Set3(np.linspace(0, 1, len(class_names)))
        for det in detections:
            x1, y1, x2, y2, conf = det[:5]
            cls_id = int(det[5]) if len(det) > 5 else 0
            color = colors[cls_id % len(colors)]
            rect = plt.Rectangle((x1,y1), x2-x1, y2-y1, fill=False, edgecolor=color, linewidth=2)
            ax.add_patch(rect)
            label = f"{class_names[cls_id]}: {conf:.2f}" if cls_id < len(class_names) else f"{conf:.2f}"
            ax.text(x1, y1-5, label, color="white", fontsize=8, bbox=dict(facecolor=color, alpha=0.7))
        ax.axis("off")
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
