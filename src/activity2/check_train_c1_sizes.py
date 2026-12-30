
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


# Load training images from split 1.
split_path = CALTECH_DIR / "splits" / "split_1.json"

with open(split_path, "r", encoding="utf-8") as file:
    split_data = json.load(file)

train_items = split_data["train"]

# Build Gabor bank once.
gabor_bank = h.serre2007_gabor_bank()

patch_sizes = [4, 8, 12, 16]

# Track minimum spatial dimensions of each C1 band.
min_heights = [float("inf")] * 4
min_widths = [float("inf")] * 4

# Count how many images have at least one eligible band.
eligible_counts = {n: 0 for n in patch_sizes}

print("Checking C1 dimensions for all training images...")

for image_index, item in enumerate(train_items):

    image_path = PROJECT_ROOT / item["path"]

    with Image.open(image_path) as image:
        image_array = np.array(
            image.convert("L"),
            dtype=np.float32
        ) / 255.0

    image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        s1 = h.s1_response(image_tensor, gabor_bank)

        c1 = pool_1c(
            s1[:len(GABOR_SCALES)],
            grids=C1_GRIDS,
            strides=C1_STRIDES,
        )

    band_shapes = []

    for band_index, band in enumerate(c1):
        height, width = band.shape[-2:]

        min_heights[band_index] = min(
            min_heights[band_index], height
        )
        min_widths[band_index] = min(
            min_widths[band_index], width
        )

        band_shapes.append((height, width))

    for n in patch_sizes:
        if any(
            height >= n and width >= n
            for height, width in band_shapes
        ):
            eligible_counts[n] += 1

    if (image_index + 1) % 25 == 0:
        print(f"Processed {image_index + 1}/{len(train_items)}")

print("\nMinimum C1 dimensions across training images:")

for i in range(4):
    print(
        f"Band {i + 1}: "
        f"minimum height={min_heights[i]}, "
        f"minimum width={min_widths[i]}"
    )

print("\nEligible images for each prototype size:")

for n in patch_sizes:
    print(f"Patch {n}x{n}: {eligible_counts[n]}/150 images")

print("\nC1 size inspection completed.")
