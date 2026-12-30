
import json
import numpy as np
import torch
from PIL import Image

import neurosush.hmax as h

from src.config import (
    PROJECT_ROOT,
    CALTECH_DIR,
    GABOR_SCALES,
    C1_GRIDS,
    C1_STRIDES,
)

from src.student_hmax import pool_1c


# 1. Load the first training image from split 1.
split_path = CALTECH_DIR / "splits" / "split_1.json"

with open(split_path, "r", encoding="utf-8") as file:
    split_data = json.load(file)

sample = split_data["train"][0]
image_path = PROJECT_ROOT / sample["path"]

print("Image:", image_path)
print("Class:", sample["label"])


# 2. Load grayscale image and convert it to a PyTorch tensor.
with Image.open(image_path) as image:
    image = image.convert("L")
    image_array = np.array(image, dtype=np.float32) / 255.0

image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)

print("\nInput image shape:", image_tensor.shape)


# 3. Create the Gabor bank and calculate S1.
gabor_bank = h.serre2007_gabor_bank()

s1_all = h.s1_response(image_tensor, gabor_bank)

print("Number of S1 scales:", len(s1_all))


# 4. Use the first eight scales: sizes 7 to 21.
s1_selected = s1_all[:len(GABOR_SCALES)]

print("Selected S1 scales:", len(s1_selected))

# 5. Calculate C1 using our own pool_1c implementation.
c1_outputs = pool_1c(
    s1_selected,
    grids=C1_GRIDS,
    strides=C1_STRIDES,
)

print("\nC1 feature maps:")

for band_index, band in enumerate(c1_outputs, start=1):
    print(f"Band {band_index}: {tuple(band.shape)}")

print("\nC1 extraction test completed successfully.")
