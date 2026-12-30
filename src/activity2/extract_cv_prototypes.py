
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms
import neurosush.hmax as h

from src.config import (
    PROJECT_ROOT,
    GABOR_SCALES,
    GABOR_GAMMA,
    RANDOM_SEED,
)
from src.student_hmax import pool_1c


PATCH_SIZES = [4, 8, 12, 16]
PROTOTYPES_PER_SIZE = 50
TOTAL_PROTOTYPES = 200

GRIDS = [8, 10, 12, 14]
STRIDES = [4, 5, 6, 7]


def load_image(sample):
    image_path = PROJECT_ROOT / sample["path"]
    image = Image.open(image_path).convert("L")
    return transforms.ToTensor()(image).unsqueeze(0)


def build_gabor_bank():
    return h.gabor_bank(
        sizes=GABOR_SCALES,
        wavelengths=[3.5, 4.6, 5.6, 6.8, 7.9, 9.1, 10.3, 11.5],
        sigmas=[2.8, 3.6, 4.5, 5.4, 6.3, 7.3, 8.2, 9.2],
        thetas=h.SERRE2007_THETAS,
        gamma=GABOR_GAMMA,
    )


def main():
    folds_path = (
        PROJECT_ROOT / "data/caltech101/folds_split_1.json"
    )

    with open(folds_path, "r", encoding="utf-8") as f:
        folds_data = json.load(f)

    bank = build_gabor_bank()

    output_root = (
        PROJECT_ROOT / "data/caltech101/cv_prototypes"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    for fold_data in folds_data["folds"]:
        fold_number = fold_data["fold"]
        train_samples = fold_data["train"]

        print("\n" + "=" * 50)
        print(f"Processing Fold {fold_number}")
        print("Training images:", len(train_samples))

        # محاسبه C1 فقط برای تصاویر Train همین Fold
        c1_dataset = []

        for image_index, sample in enumerate(train_samples):
            image_tensor = load_image(sample)

            with torch.no_grad():
                s1 = h.s1_response(image_tensor, bank)
                
                c1 = pool_1c(
                    s1,
                    grids=GRIDS,
                    strides=STRIDES,
                )

            c1_dataset.append(c1)

            if (image_index + 1) % 20 == 0:
                print(
                    f"Processed {image_index + 1}/"
                    f"{len(train_samples)} images"
                )

        # پیدا کردن تمام موقعیت‌های معتبر برای هر اندازه Patch
        candidates = {
            size: [] for size in PATCH_SIZES
        }

        for image_index, c1_bands in enumerate(c1_dataset):
            for band_index, band in enumerate(c1_bands):
                height, width = band.shape[-2:]

                for patch_size in PATCH_SIZES:
                    if height < patch_size or width < patch_size:
                        continue

                    for row in range(height - patch_size + 1):
                        for col in range(width - patch_size + 1):
                            candidates[patch_size].append(
                                (image_index, band_index, row, col)
                            )

        # انتخاب تصادفی 50 پروتوتایپ از هر اندازه
        rng = np.random.default_rng(
            RANDOM_SEED + fold_number
        )

        prototypes_by_size = {}
        metadata_by_size = {}

        for patch_size in PATCH_SIZES:
            available = candidates[patch_size]

            if len(available) < PROTOTYPES_PER_SIZE:
                raise RuntimeError(
                    f"Not enough candidates for "
                    f"patch size {patch_size}"
                )

            selected_indices = rng.choice(
                len(available),
                size=PROTOTYPES_PER_SIZE,
                replace=False,
            )

            selected_patches = []
            selected_metadata = []

            for candidate_index in selected_indices:
                image_index, band_index, row, col = (
                    available[int(candidate_index)]
                )

                band = c1_dataset[image_index][band_index]

                patch = band[
                    :,
                    :,
                    row:row + patch_size,
                    col:col + patch_size,
                ]

                selected_patches.append(patch.squeeze(0))

                sample = train_samples[image_index]

                selected_metadata.append({
                    "path": sample["path"],
                    "label": sample["label"],
                    "band_index": band_index,
                    "row": row,
                    "col": col,
                    "patch_size": patch_size,
                })

            prototypes_by_size[patch_size] = torch.stack(
                selected_patches
            )

            metadata_by_size[patch_size] = selected_metadata

            print(
                f"Patch {patch_size}x{patch_size}: "
                f"{len(selected_patches)} prototypes"
            )

        # ذخیره پروتوتایپ‌های این Fold
        fold_dir = output_root / f"fold_{fold_number}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        prototype_path = (
            fold_dir / f"prototypes_N{TOTAL_PROTOTYPES}.pt"
        )

        metadata_path = (
            fold_dir / f"metadata_N{TOTAL_PROTOTYPES}.json"
        )

        torch.save(prototypes_by_size, prototype_path)

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(
                metadata_by_size,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print("Saved:", prototype_path)
        print("Saved:", metadata_path)

        # کنترل تعداد پروتوتایپ‌ها
        total = sum(
            tensor.shape[0]
            for tensor in prototypes_by_size.values()
        )

        print("Total prototypes:", total)
        assert total == TOTAL_PROTOTYPES

    print("\nAll Fold prototypes created successfully.")


if __name__ == "__main__":
    main()
