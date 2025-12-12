# dataset_clean.py
# checks for corrupted images and removes
# also convert non-rgb images to rgb
from PIL import Image
import os

root = "data_split"

removed = 0
converted = 0

for dirpath, _, filenames in os.walk(root):
    for fn in filenames:
        if fn.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(dirpath, fn)
            try:
                with Image.open(path) as img:
                    img.verify()

                with Image.open(path) as img:
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                        img.save(path)
                        converted += 1

            except Exception:
                os.remove(path)
                removed += 1

print(f"Removed corrupted images: {removed}")
print(f"Converted images to RGB: {converted}")