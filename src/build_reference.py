import os
import torch
import torchvision.transforms as T
from PIL import Image
from config import REFERENCE_DIR, EMBEDDING_PATH, NUM_AUGMENTS
from utils import encode_image_pil
import numpy as np
import cv2

augment = T.Compose([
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

    # Rectangle slightly inset from borders
    rect = (10, 10, w - 20, h - 20)

    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)

    cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)

    # Foreground mask
    mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        1,
        0
    ).astype("uint8")

    # Apply mask
    img = img * mask[:, :, None]

    img = crop_to_foreground(foreground_mask_pil(img))

    return Image.fromarray(img)

def crop_to_foreground(image):
    arr = np.array(image)
    ys, xs = np.where(arr.sum(axis=2) > 0)
    if len(xs) == 0:
        return image
    return image.crop((xs.min(), ys.min(), xs.max(), ys.max()))

def fast_background_remove(image, thresh=20):
    arr = np.array(image)
    bg = arr[0, 0]  # top-left pixel as background
    diff = np.linalg.norm(arr - bg, axis=2)
    mask = diff > thresh
    arr[~mask] = 0
    return Image.fromarray(arr)

def embed_folder(folder):
    embeddings = []

    for img_name in os.listdir(folder):
        if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
            
        path = os.path.join(folder, img_name)
        if not img_name.lower().split(".").endswith("_masked"):
            masked_path = path.replace(".", "_masked.")

        if os.path.exists(masked_path):
            image = Image.open(masked_path).convert("RGB")
        else:
            image = Image.open(path).convert("RGB")
            # image = crop_to_foreground(foreground_mask_pil(image)) #default
            image = crop_to_foreground(fast_background_remove(image)) #custom

            image.save(masked_path)

        for _ in range(NUM_AUGMENTS):
            emb = encode_image_pil(augment(image))
            embeddings.append(emb)

    return torch.cat(embeddings) if embeddings else None


def build_reference():
    db = {}

    for class_name in os.listdir(REFERENCE_DIR):
        class_path = os.path.join(REFERENCE_DIR, class_name)
        if not os.path.isdir(class_path):
            continue

        pos_path = os.path.join(class_path, "positive")
        neg_path = os.path.join(class_path, "negative")

        pos_emb = embed_folder(pos_path) if os.path.exists(pos_path) else None
        neg_emb = embed_folder(neg_path) if os.path.exists(neg_path) else None

        if pos_emb is not None:
            db[class_name] = {
                "positive": pos_emb,
                "negative": neg_emb
            }
            print(f"{class_name}: +{len(pos_emb)} / -{0 if neg_emb is None else len(neg_emb)}")

    torch.save(db, EMBEDDING_PATH)

if __name__ == "__main__":
    build_reference()
