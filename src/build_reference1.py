import os
import torch
import torchvision.transforms as T
from PIL import Image
from config import REFERENCE_DIR, EMBEDDING_PATH, NUM_AUGMENTS
from utils import encode_image_pil
import numpy as np
import cv2
import json

# Augmentations WITHOUT rotation for pose-aware training
augment_no_rotation = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.ColorJitter(0.3, 0.3, 0.3, 0.1),
])

# Original augmentation with rotation
augment_with_rotation = T.Compose([
    T.RandomRotation(70),
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.ColorJitter(0.3, 0.3, 0.3, 0.1),
])

def foreground_mask_pil(image: Image.Image) -> Image.Image:
    """
    Removes background using GrabCut.
    Assumes object is roughly centered.
    """
    img = np.array(image)
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (10, 10, w - 20, h - 20)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
    mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        1,
        0
    ).astype("uint8")
    img = img * mask[:, :, None]
    return Image.fromarray(img)

def crop_to_foreground(image):
    arr = np.array(image)
    ys, xs = np.where(arr.sum(axis=2) > 0)
    if len(xs) == 0:
        return image
    return image.crop((xs.min(), ys.min(), xs.max(), xs.max()))

def fast_background_remove(image, thresh=20):
    arr = np.array(image)
    bg = arr[0, 0]
    diff = np.linalg.norm(arr - bg, axis=2)
    mask = diff > thresh
    arr[~mask] = 0
    return Image.fromarray(arr)

def parse_pose_from_filename(filename):
    """
    Parse pose information from filename.
    Expected formats:
    - image_0deg.jpg -> 0 degrees
    - image_front.jpg -> 'front'
    - image_rotation_90.jpg -> 90 degrees
    - image.jpg -> None (unknown pose)
    """
    lower = filename.lower()
    
    # Check for degree notation
    import re
    deg_match = re.search(r'(\d+)deg', lower)
    if deg_match:
        return int(deg_match.group(1))
    
    # Check for rotation_ notation
    rot_match = re.search(r'rotation[_-](\d+)', lower)
    if rot_match:
        return int(rot_match.group(1))
    
    # Check for named orientations
    orientation_map = {
        'front': 0,
        'right': 90,
        'back': 180,
        'left': 270,
        'top': 'top',
        'bottom': 'bottom'
    }
    
    for key, value in orientation_map.items():
        if key in lower:
            return value
    
    return None

def load_pose_labels(folder):
    """
    Load pose labels from a JSON file in the folder.
    Expected format: {"image1.jpg": 0, "image2.jpg": 90, ...}
    """
    label_path = os.path.join(folder, "pose_labels.json")
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            return json.load(f)
    return {}

def rotate_image_exact(image, angle):
    """Rotate image by exact angle"""
    return image.rotate(-angle, expand=True, fillcolor=(0, 0, 0))

def embed_folder_with_pose(folder, use_pose_augmentation=True):
    """
    Embed images with pose information.
    Returns: list of (embedding, pose_label) tuples
    """
    embeddings = []
    pose_labels_file = load_pose_labels(folder)
    
    for img_name in os.listdir(folder):
        if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        
        path = os.path.join(folder, img_name)
        masked_path = path.replace(".", "_masked.")
        
        # Load or create masked image
        if os.path.exists(masked_path):
            image = Image.open(masked_path).convert("RGB")
        else:
            image = Image.open(path).convert("RGB")
            image = crop_to_foreground(fast_background_remove(image))
            image.save(masked_path)
        
        # Get pose label
        pose = pose_labels_file.get(img_name)
        if pose is None:
            pose = parse_pose_from_filename(img_name)
        
        # Generate augmented samples
        if use_pose_augmentation and pose is not None and isinstance(pose, int):
            # For known poses, augment WITHOUT rotation to preserve pose info
            for _ in range(NUM_AUGMENTS):
                emb = encode_image_pil(augment_no_rotation(image))
                embeddings.append((emb, pose))
            
            # Optional: Add rotated versions with adjusted pose labels
            for rot_angle in [90, 180, 270]:
                rotated = rotate_image_exact(image, rot_angle)
                new_pose = (pose + rot_angle) % 360
                for _ in range(NUM_AUGMENTS // 2):
                    emb = encode_image_pil(augment_no_rotation(rotated))
                    embeddings.append((emb, new_pose))
        else:
            # Unknown pose: use standard augmentation
            for _ in range(NUM_AUGMENTS):
                emb = encode_image_pil(augment_with_rotation(image))
                embeddings.append((emb, pose))
    
    return embeddings

def build_reference(enable_pose_detection=True):
    """
    Build reference database with optional pose information.
    
    Structure:
    {
        "class_name": {
            "positive": embeddings_tensor,
            "negative": embeddings_tensor,
            "positive_poses": pose_list,  # Optional
            "negative_poses": pose_list,  # Optional
            "has_pose": bool
        }
    }
    """
    db = {}
    
    for class_name in os.listdir(REFERENCE_DIR):
        class_path = os.path.join(REFERENCE_DIR, class_name)
        if not os.path.isdir(class_path):
            continue
        
        pos_path = os.path.join(class_path, "positive")
        neg_path = os.path.join(class_path, "negative")
        
        # Embed with pose information
        if enable_pose_detection:
            pos_data = embed_folder_with_pose(pos_path) if os.path.exists(pos_path) else []
            neg_data = embed_folder_with_pose(neg_path) if os.path.exists(neg_path) else []
            
            if pos_data:
                pos_emb = torch.stack([x[0] for x in pos_data])
                pos_poses = [x[1] for x in pos_data]
                
                neg_emb = torch.stack([x[0] for x in neg_data]) if neg_data else None
                neg_poses = [x[1] for x in neg_data] if neg_data else None
                
                has_pose = any(p is not None for p in pos_poses)
                
                db[class_name] = {
                    "positive": pos_emb,
                    "negative": neg_emb,
                    "positive_poses": pos_poses,
                    "negative_poses": neg_poses,
                    "has_pose": has_pose
                }
                
                pose_info = f" [pose-aware]" if has_pose else ""
                print(f"{class_name}: +{len(pos_emb)} / -{0 if neg_emb is None else len(neg_emb)}{pose_info}")
        else:
            # Original behavior without pose
            from build_reference_original import embed_folder
            pos_emb = embed_folder(pos_path) if os.path.exists(pos_path) else None
            neg_emb = embed_folder(neg_path) if os.path.exists(neg_path) else None
            
            if pos_emb is not None:
                db[class_name] = {
                    "positive": pos_emb,
                    "negative": neg_emb,
                    "has_pose": False
                }
                print(f"{class_name}: +{len(pos_emb)} / -{0 if neg_emb is None else len(neg_emb)}")
    
    torch.save(db, EMBEDDING_PATH)
    print(f"\nSaved reference database to {EMBEDDING_PATH}")

if __name__ == "__main__":
    build_reference(enable_pose_detection=True)