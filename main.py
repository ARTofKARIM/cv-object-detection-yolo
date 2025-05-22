"""Main entry point for YOLO object detection."""
import argparse
import yaml
import cv2
from src.model import YOLODetector
from src.inference import Detector

def main():
    parser = argparse.ArgumentParser(description="YOLO Object Detection")
    parser.add_argument("--image", help="Path to input image")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--weights", help="Model weights path")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    with open(config["data"]["class_names_file"]) as f:
        class_names = [l.strip() for l in f.readlines()]

    model = YOLODetector(num_classes=len(class_names))
    if args.weights:
        import torch
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))

    detector = Detector(model, class_names, tuple(config["model"]["input_size"]),
                         config["model"]["confidence_threshold"], config["model"]["nms_threshold"])

    if args.image:
        image = cv2.imread(args.image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = detector.detect(image)
        result = detector.draw_detections(image.copy(), detections)
        cv2.imwrite("results/detection_output.jpg", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        print(f"Detected {len(detections)} objects")

if __name__ == "__main__":
    main()
