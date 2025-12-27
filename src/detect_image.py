from PIL import Image, ImageDraw, ImageFont
import torch
from .utils import encode_image_path, encode_image_pil
from .config import EMBEDDING_PATH, SIMILARITY_THRESHOLD, NEGATIVE_PENALTY

def detect(image_path, return_pose=False):
    """
    Detect object class and optionally pose from image.
    
    Args:
        image_path: Path to image file
        return_pose: If True, also return predicted pose
    
    Returns:
        If return_pose=False: (best_class, best_score, detected)
        If return_pose=True: (best_class, best_score, detected, pose)
    """
    db = torch.load(EMBEDDING_PATH)
    test_emb = encode_image_path(image_path)
    
    # Ensure test_emb is 1D
    if test_emb.dim() == 2:
        test_emb = test_emb.squeeze(0)
    
    best_class = None
    best_score = float("-inf")
    best_pose = None
    
    for class_name, refs in db.items():
        # Compute cosine similarity
        pos_sim = torch.cosine_similarity(test_emb.unsqueeze(0), refs["positive"])
        pos_max_sim = pos_sim.max().item()
        
        neg_sim = 0.0
        if refs["negative"] is not None:
            neg_sim = torch.cosine_similarity(test_emb.unsqueeze(0), refs["negative"]).max().item()
        
        score = pos_max_sim - NEGATIVE_PENALTY * neg_sim
        
        if score > best_score:
            best_score = score
            best_class = class_name
            
            # Get pose from most similar positive example
            if return_pose and refs.get("has_pose", False):
                best_idx = pos_sim.argmax().item()
                best_pose = refs["positive_poses"][best_idx]
    
    detected = best_score >= SIMILARITY_THRESHOLD
    
    if return_pose:
        return best_class, best_score, detected, best_pose
    return best_class, best_score, detected


def sliding_windows_from_image(image_path, sizes, stride):
    image = Image.open(image_path)
    w, h = image.size

    dmin = min(w, h)
    sizes = [(int)(dmin*size) for size in sizes]
    
    return list(sliding_windows(w, h, sizes, stride))


def sliding_windows(w, h, sizes, stride):
    for s in sizes:
        for y in range(0, h - s + 1, stride):
            for x in range(0, w - s + 1, stride):
                yield (x, y, x + s, y + s)


def score_embedding(test_emb, db, return_pose=False):
    """
    Score an embedding against reference database.
    
    Args:
        test_emb: Embedding tensor
        db: Reference database
        return_pose: If True, also return predicted pose
    
    Returns:
        If return_pose=False: (best_class, best_score)
        If return_pose=True: (best_class, best_score, pose)
    """
    # Ensure test_emb is 1D
    if test_emb.dim() == 2:
        test_emb = test_emb.squeeze(0)
    
    best_class = None
    best_score = float("-inf")
    best_pose = None
    
    for class_name, refs in db.items():
        # Compute cosine similarity
        pos_sim = torch.cosine_similarity(test_emb.unsqueeze(0), refs["positive"])
        pos_max_sim = pos_sim.max().item()
        
        neg_sim = 0.0
        if refs["negative"] is not None:
            neg_sim = torch.cosine_similarity(test_emb.unsqueeze(0), refs["negative"]).max().item()
        
        score = pos_max_sim - NEGATIVE_PENALTY * neg_sim
        
        if score > best_score:
            best_score = score
            best_class = class_name
            
            # Get pose from most similar positive example
            if return_pose and refs.get("has_pose", False):
                best_idx = pos_sim.argmax().item()
                best_pose = refs["positive_poses"][best_idx]
    
    if return_pose:
        return best_class, best_score, best_pose
    return best_class, best_score


def detect_boxes(image_path, boxes, detect_pose=False):
    """
    Detect objects in specified bounding boxes.
    
    Args:
        image_path: Path to image file
        boxes: List of bounding boxes (x1, y1, x2, y2)
        detect_pose: If True, include pose predictions
    
    Returns:
        List of detection dictionaries with keys:
        - box: (x1, y1, x2, y2)
        - class: detected class name
        - score: confidence score
        - pose: orientation (only if detect_pose=True and available)
    """
    db = torch.load(EMBEDDING_PATH)
    image = Image.open(image_path).convert("RGB")
    detections = []
    
    for box in boxes:
        crop = image.crop(box)
        emb = encode_image_pil(crop)
        
        if detect_pose:
            cls, score, pose = score_embedding(emb, db, return_pose=True)
            if score >= SIMILARITY_THRESHOLD:
                detection = {
                    "box": box,
                    "class": cls,
                    "score": score
                }
                if pose is not None:
                    detection["pose"] = pose
                detections.append(detection)
        else:
            cls, score = score_embedding(emb, db, return_pose=False)
            if score >= SIMILARITY_THRESHOLD:
                detections.append({
                    "box": box,
                    "class": cls,
                    "score": score
                })
    
    return detections


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def nms(detections, iou_thresh=0.4):
    """Non-maximum suppression to remove duplicate detections"""
    detections = sorted(detections, key=lambda x: x["score"], reverse=True)
    keep = []
    while detections:
        best = detections.pop(0)
        keep.append(best)
        detections = [
            d for d in detections
            if d["class"] != best["class"] or
               iou(d["box"], best["box"]) < iou_thresh
        ]
    return keep


def format_pose(pose):
    """Format pose for display"""
    if pose is None:
        return ""
    if isinstance(pose, (int, float)):
        return f"{int(pose)}°"
    return str(pose)


def draw_detections(image_path, detections, show_pose=True):
    """
    Draw detection boxes and labels on image.
    
    Args:
        image_path: Path to image file
        detections: List of detection dictionaries
        show_pose: If True, include pose in label
    
    Returns:
        PIL Image with drawn detections
    """
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    
    # Try to load a font, fall back to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    for d in detections:
        box = d["box"]
        
        # Build label
        label = f"{d['class']} {d['score']:.2f}"
        if show_pose and "pose" in d:
            pose_str = format_pose(d["pose"])
            if pose_str:
                label += f" {pose_str}"
        
        # Draw box
        draw.rectangle(box, outline="red", width=3)
        
        # Draw label background
        text_bbox = draw.textbbox((box[0], box[1] - 20), label, font=font)
        draw.rectangle(text_bbox, fill="red")
        
        # Draw label text
        draw.text((box[0], box[1] - 20), label, fill="white", font=font)
        
        # Optional: Draw orientation arrow for angular poses
        if show_pose and "pose" in d and isinstance(d["pose"], (int, float)):
            draw_orientation_arrow(draw, box, d["pose"])
    
    return image


def draw_orientation_arrow(draw, box, angle):
    """
    Draw an arrow indicating orientation inside the bounding box.
    
    Args:
        draw: ImageDraw object
        box: (x1, y1, x2, y2)
        angle: Orientation in degrees (0 = right, 90 = down, etc.)
    """
    import math
    
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    
    # Arrow length is 1/3 of box size
    length = min(x2 - x1, y2 - y1) / 3
    
    # Convert angle to radians (rotate coordinate system: 0° = up)
    rad = math.radians(angle - 90)
    
    # Calculate arrow endpoint
    ex = cx + length * math.cos(rad)
    ey = cy + length * math.sin(rad)
    
    # Draw arrow line
    draw.line([(cx, cy), (ex, ey)], fill="yellow", width=2)
    
    # Draw arrowhead
    arrow_size = length / 4
    head_angle1 = rad + math.radians(150)
    head_angle2 = rad - math.radians(150)
    
    hx1 = ex + arrow_size * math.cos(head_angle1)
    hy1 = ey + arrow_size * math.sin(head_angle1)
    hx2 = ex + arrow_size * math.cos(head_angle2)
    hy2 = ey + arrow_size * math.sin(head_angle2)
    
    draw.line([(ex, ey), (hx1, hy1)], fill="yellow", width=2)
    draw.line([(ex, ey), (hx2, hy2)], fill="yellow", width=2)


# Convenience function for full detection pipeline
def detect_objects_with_pose(image_path, window_sizes=[96, 128, 160, 192], 
                             stride=48, nms_thresh=0.4):
    """
    Complete detection pipeline with pose estimation.
    
    Args:
        image_path: Path to image
        window_sizes: List of window sizes for sliding window
        stride: Stride for sliding window
        nms_thresh: IoU threshold for NMS
    
    Returns:
        tuple: (detections, annotated_image)
    """
    # Generate sliding windows
    boxes = list(sliding_windows_from_image(image_path, window_sizes, stride))
    
    # Detect in each box
    detections = detect_boxes(image_path, boxes, detect_pose=True)
    
    # Apply NMS
    detections = nms(detections, nms_thresh)
    
    # Draw results
    result_image = draw_detections(image_path, detections, show_pose=True)
    
    return detections, result_image