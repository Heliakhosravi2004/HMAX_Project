
import sys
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
    RANDOM_SEED,
)

from src.student_hmax import pool_1c


# Configuration
PATCH_SIZES = [4, 8, 12, 16]
PROTOTYPES_PER_SIZE = 250
NOISE_SIGMA = 0.1

SPLIT_NUMBER = int(sys.argv[1]) if len(sys.argv) > 1 else 1

OUTPUT_DIR = CALTECH_DIR / f"prototypes_noisy_split{SPLIT_NUMBER}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"

rng = np.random.default_rng(RANDOM_SEED + SPLIT_NUMBER)


# Load training split
split_path = CALTECH_DIR / "splits" / f"split_{SPLIT_NUMBER}.json"

with open(split_path, "r", encoding="utf-8") as file:
    split_data = json.load(file)

train_items = split_data["train"]
print("Training images:", len(train_items))


# Build Gabor bank
gabor_bank = h.serre2007_gabor_bank()


# Compute C1 from noisy training images
c1_dataset = []

print("\nComputing C1 from noisy images...")

for image_index, item in enumerate(train_items):

    image_path = PROJECT_ROOT / item["path"]

    with Image.open(image_path) as image:
        image_array = np.array(
            image.convert("L"),
            dtype=np.float32
        ) / 255.0

    # Add Gaussian noise
    noise = rng.normal(
        loc=0.0,
        scale=NOISE_SIGMA,
        size=image_array.shape
    ).astype(np.float32)

    noisy_array = np.clip(
        image_array + noise,
        0.0,
        1.0
    )

    image_tensor = torch.from_numpy(
        noisy_array
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        s1 = h.s1_response(image_tensor, gabor_bank)

        c1 = pool_1c(
            s1[:len(GABOR_SCALES)],
            grids=C1_GRIDS,
            strides=C1_STRIDES,
        )

    c1_dataset.append({
        "c1": [band[0].cpu() for band in c1],
        "image_index": image_index,
        "image_path": item["path"],
        "label": item["label"],
    })

    if (image_index + 1) % 25 == 0:
        print(f"Processed {image_index + 1}/{len(train_items)}")


# Extract random prototypes
prototypes_by_size = {}
metadata_by_size = {}

print("\nExtracting noisy prototypes...")

for patch_size in PATCH_SIZES:

    candidates = []

    for record_index, record in enumerate(c1_dataset):

        for band_index, band in enumerate(record["c1"]):

            _, height, width = band.shape

            if height < patch_size or width < patch_size:
                continue

            for row in range(height - patch_size + 1):
                for col in range(width - patch_size + 1):
                    candidates.append(
                        (record_index, band_index, row, col)
                    )

    if len(candidates) < PROTOTYPES_PER_SIZE:
        raise RuntimeError(
            f"Not enough candidates for patch size {patch_size}"
        )

    selected_indices = rng.choice(
        len(candidates),
        size=PROTOTYPES_PER_SIZE,
        replace=False
    )

    selected_prototypes = []
    selected_metadata = []

    for candidate_index in selected_indices:

        record_index, band_index, row, col = (
            candidates[int(candidate_index)]
        )

        record = c1_dataset[record_index]
        band = record["c1"][band_index]

        patch = band[
            :,
            row:row + patch_size,
            col:col + patch_size
        ]

        selected_prototypes.append(patch.clone())

        selected_metadata.append({
            "image_path": record["image_path"],
            "label": record["label"],
            "band_index": band_index,
            "row": row,
            "col": col,
            "patch_size": patch_size,
            "noise_sigma": NOISE_SIGMA,
        })

    prototypes_by_size[patch_size] = torch.stack(
        selected_prototypes
    )

    metadata_by_size[patch_size] = selected_metadata

    print(f"Patch {patch_size}x{patch_size}: 250 prototypes")


# Save results
for patch_size in PATCH_SIZES:

    torch.save(
        prototypes_by_size[patch_size],
        OUTPUT_DIR / f"prototypes_{patch_size}.pt"
    )

    with open(
        OUTPUT_DIR / f"metadata_{patch_size}.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata_by_size[patch_size],
            file,
            ensure_ascii=False,
            indent=2
        )

print("\nNoisy prototype extraction completed.")
print("Saved to:", OUTPUT_DIR)
