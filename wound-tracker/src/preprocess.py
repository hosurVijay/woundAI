import cv2
import os
import albumentations as A

# Resolve directories relative to this script's location to avoid CWD issues
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

# Default guesses (will be auto-corrected if missing)
RAW_IMG_DIR = os.path.join(DATA_DIR, "processed", "images", "test_images_copy")
RAW_MASK_DIR = os.path.join(DATA_DIR, "processed", "masks", "test_masks_copy")
PROCESSED_IMG_DIR = os.path.join(DATA_DIR, "processed", "images")
PROCESSED_MASK_DIR = os.path.join(DATA_DIR, "processed", "masks")


def find_first_png_dir(parent_dir: str) -> str:
    if not os.path.isdir(parent_dir):
        return ""
    # Prefer subfolders with many pngs
    candidates = []
    for name in os.listdir(parent_dir):
        sub = os.path.join(parent_dir, name)
        if not os.path.isdir(sub):
            continue
        try:
            count = sum(1 for f in os.listdir(sub) if f.lower().endswith(".png"))
        except PermissionError:
            count = 0
        if count > 0:
            candidates.append((count, sub))
    if not candidates:
        return ""
    candidates.sort(reverse=True)
    return candidates[0][1]

# Ensure input directories exist
# Temporary debug lines to add to your script
#1234

# Auto-discover image/mask dirs if defaults don't exist
if not os.path.isdir(RAW_IMG_DIR):
    auto_img = find_first_png_dir(os.path.join(DATA_DIR, "images"))
    if auto_img:
        RAW_IMG_DIR = auto_img
if not os.path.isdir(RAW_MASK_DIR):
    auto_mask = find_first_png_dir(os.path.join(DATA_DIR, "masks"))


    if auto_mask:
        RAW_MASK_DIR = auto_mask

if not os.path.isdir(RAW_IMG_DIR):
    raise FileNotFoundError(f"Image directory not found: {RAW_IMG_DIR}")
if not os.path.isdir(RAW_MASK_DIR):
    raise FileNotFoundError(f"Mask directory not found: {RAW_MASK_DIR}")

os.makedirs(PROCESSED_IMG_DIR, exist_ok=True)
os.makedirs(PROCESSED_MASK_DIR, exist_ok=True)

# Define preprocessing/augmentation (keep images uint8 for saving)
transform = A.Compose([
    A.Resize(256, 256),
])

for fname in os.listdir(RAW_IMG_DIR):
    if not fname.endswith(".png"):
        continue

    img_path = os.path.join(RAW_IMG_DIR, fname)
    mask_path = os.path.join(RAW_MASK_DIR, fname)
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"❌ Image not found or cannot be read: {img_path}")
        continue
    if mask is None:
        print(f"❌ Mask not found or cannot be read: {mask_path}")
        continue

    # Apply transform
    augmented = transform(image=img, mask=mask)
    img_proc = augmented['image']
    mask_proc = augmented['mask']

    # Save processed
    cv2.imwrite(os.path.join(PROCESSED_IMG_DIR, fname), img_proc)
    cv2.imwrite(os.path.join(PROCESSED_MASK_DIR, fname), mask_proc)

print("Preprocessing done!")
