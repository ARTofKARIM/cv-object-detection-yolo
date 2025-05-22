# YOLO Object Detection

A YOLO-inspired object detection system built from scratch in PyTorch with Darknet53 backbone, multi-scale detection heads, and non-maximum suppression.

## Architecture
```
cv-object-detection-yolo/
├── src/
│   ├── data_loader.py    # YOLO-format dataset loading
│   ├── model.py          # Darknet53 + YOLO detection heads
│   ├── loss.py           # YOLO loss function
│   ├── nms.py            # Non-Maximum Suppression
│   ├── inference.py      # Detection pipeline
│   ├── evaluation.py     # mAP computation
│   └── visualization.py  # Bounding box visualization
├── config/
│   ├── config.yaml
│   └── classes.txt
├── tests/test_nms.py
└── main.py
```

## Features
- Darknet53 backbone with residual connections
- Multi-scale detection (3 scales)
- NMS post-processing
- mAP evaluation
- YOLO-format data loading with augmentation

## Installation
```bash
git clone https://github.com/mouachiqab/cv-object-detection-yolo.git
cd cv-object-detection-yolo
pip install -r requirements.txt
```

## Usage
```bash
python main.py --image data/test.jpg --config config/config.yaml
```

## Technologies
- Python 3.9+, PyTorch, OpenCV, pycocotools







