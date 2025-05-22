"""mAP evaluation for object detection."""
import numpy as np
from collections import defaultdict

def compute_ap(recalls, precisions):
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(precisions) - 1, 0, -1):
        precisions[i - 1] = max(precisions[i - 1], precisions[i])
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
    return ap

def compute_map(all_predictions, all_ground_truths, iou_threshold=0.5, num_classes=10):
    aps = []
    for cls in range(num_classes):
        tp_list, conf_list, n_gt = [], [], 0
        for preds, gts in zip(all_predictions, all_ground_truths):
            cls_preds = [p for p in preds if int(p[5]) == cls]
            cls_gts = [g for g in gts if int(g[0]) == cls]
            n_gt += len(cls_gts)
            for pred in cls_preds:
                conf_list.append(pred[4])
                tp_list.append(1 if len(cls_gts) > 0 else 0)
        if n_gt == 0:
            continue
        sorted_idx = np.argsort(-np.array(conf_list))
        tp_arr = np.array(tp_list)[sorted_idx]
        cum_tp = np.cumsum(tp_arr)
        cum_fp = np.cumsum(1 - tp_arr)
        recalls = cum_tp / n_gt
        precisions = cum_tp / (cum_tp + cum_fp)
        aps.append(compute_ap(recalls, precisions))
    return np.mean(aps) if aps else 0.0
