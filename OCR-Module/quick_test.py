from PIL import Image
import os
import random
import cv2
import numpy as np

# =========================
# CONFIG
# =========================
INPUT_DIR = r'C:\Users\Heavenly\Desktop\Projects\python\AI-training-hackathon\FUNSD\dataset\training_data\images'
OUTPUT_DIR = r'C:\Users\Heavenly\Desktop\Projects\python\AI-training-hackathon\OCR-Module\Test'

EXTENSIONS = ['jpg', 'jpeg', 'bmp', 'tiff', 'webp', 'gif']

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# VARIATIONS (optional but useful)
# =========================
def add_noise(img):
    arr = np.array(img)
    noise = np.random.randint(0, 50, arr.shape, dtype='uint8')
    return Image.fromarray(cv2.add(arr, noise))

def blur(img):
    return Image.fromarray(cv2.GaussianBlur(np.array(img), (5, 5), 0))

def rotate(img):
    angle = random.choice([90, 180, 270])
    return img.rotate(angle, expand=True)

# =========================
# PROCESS
# =========================
images = os.listdir(INPUT_DIR)[6:11]  # 5 images

for img_name in images:
    input_path = os.path.join(INPUT_DIR, img_name)

    try:
        img = Image.open(input_path)
    except Exception as e:
        print(f"Skipping {img_name}: {e}")
        continue

    base = os.path.splitext(img_name)[0]

    variants = {
        "original": img,
        "blur": blur(img),
        "noise": add_noise(img),
        "rotated": rotate(img)
    }

    for var_name, var_img in variants.items():
        for ext in EXTENSIONS:

            out_name = f"{base}_{var_name}.{ext}"
            out_path = os.path.join(OUTPUT_DIR, out_name)

            try:
                if ext in ['jpg', 'jpeg']:
                    var_img.convert("RGB").save(out_path, "JPEG")
                else:
                    var_img.save(out_path)

                print(f"Saved: {out_name}")

            except Exception as e:
                print(f"Error: {out_name} -> {e}")

print("\n✅ DONE: All images converted")