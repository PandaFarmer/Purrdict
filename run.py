import sys
from src.detect_image import (
    detect_boxes,
    sliding_windows,
    nms,
    draw_detections
)

from src.detect_image import sliding_windows_from_image

# -----------------------------
# CLI
# -----------------------------
if len(sys.argv) < 2:
    print("Usage: python run.py data/test/scene1.jpg")
    sys.exit(1)

image_path = sys.argv[1]

# -----------------------------
# Window configuration
# -----------------------------

WINDOW_SIZES = [192, 256, 312, 398]
WINDOW_SIZE_RATIOS = [.2, .4, .6, .8, .9]
STRIDE = 48

# -----------------------------
# Run detection
# -----------------------------
# boxes = sliding_windows_from_image(image_path, WINDOW_SIZES, STRIDE)
boxes = sliding_windows_from_image(image_path, WINDOW_SIZE_RATIOS, STRIDE)
detections = detect_boxes(image_path, boxes)
detections = nms(detections)

DETECTION_SCORE_THRESHOLD = .90

def best_by_label(items, label, score):
    best_by_label = {}

    for item in items:
        _label = item[label]
        if _label not in best_by_label or item[score] > best_by_label[_label][score]:
            best_by_label[_label] = item

    return list(best_by_label.values())

from itertools import groupby

def best_by_label_groupby(items, label, score):
    items_sorted = sorted(items, key=lambda x: x[label])

    return [
        max(group, key=lambda x: x[score])
        for _, group in groupby(items_sorted, key=lambda x: x[label])
    ]

# -----------------------------
# Output
# -----------------------------
if not detections:
    print("No objects detected.")
else:
    print(f"Detected {len(detections)} object(s):")
    for d in detections:
        print(
            f" - {d['class']} | score={d['score']:.3f} | box={d['box']}"
        )

    filtered_detections = [d for d in detections if d['score'] > DETECTION_SCORE_THRESHOLD]
    filtered_detections = best_by_label_groupby(filtered_detections, 'class', 'score')

    output_image = draw_detections(image_path, filtered_detections)
    output_path = "output.jpg"
    output_image.save(output_path)
    print(f"Saved result to {output_path}")
