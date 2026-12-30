
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.datasets import Caltech101

from src.config import CALTECH_DIR, RANDOM_SEED


# Project class name : actual Caltech-101 category
CLASS_MAPPING = {
    "Faces": "Faces",
    "Motorbikes": "Motorbikes",
    "airplanes": "airplanes",
    "side_car": "car_side",
    "Leopards": "Leopards",
}

TRAIN_PER_CLASS = 30
TEST_PER_CLASS = 50
NUM_SPLITS = 3
TARGET_HEIGHT = 140

DATASET_ROOT = CALTECH_DIR / "caltech101"
PROCESSED_DIR = CALTECH_DIR / "processed"
SPLITS_DIR = CALTECH_DIR / "splits"


def convert_to_y_and_resize(image_path, output_path):
    """Convert RGB image to Y channel and resize to height 140."""

    with Image.open(image_path) as image:
        # Convert RGB to YCbCr and keep only the Y channel.
        y_channel = image.convert("YCbCr").getchannel(0)

        original_width, original_height = y_channel.size

        # Preserve aspect ratio.
        new_width = round(
            original_width * TARGET_HEIGHT / original_height
        )

        resized = y_channel.resize(
            (new_width, TARGET_HEIGHT),
            Image.Resampling.LANCZOS
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(output_path, format="PNG")

    return resized.size



def collect_class_images(dataset):
    """Find source image paths using torchvision's index and y arrays."""

    selected = {
        project_name: []
        for project_name in CLASS_MAPPING
    }

    for i in range(len(dataset)):
        target = dataset.y[i]
        image_number = dataset.index[i]

        dataset_class = dataset.categories[target]

        for project_name, actual_name in CLASS_MAPPING.items():
            if dataset_class == actual_name:
                image_path = (
                    Path(dataset.root)
                    / "101_ObjectCategories"
                    / dataset_class
                    / f"image_{image_number:04d}.jpg"
                )

                if not image_path.exists():
                    raise FileNotFoundError(image_path)

                selected[project_name].append(image_path)
                break

    for class_name in selected:
        selected[class_name] = sorted(selected[class_name])

    return selected



def prepare_images(selected_images):
    """Preprocess and save all images from the selected classes."""

    prepared = {}

    for class_name, image_paths in selected_images.items():
        print(f"\nPreparing {class_name}: {len(image_paths)} images")

        prepared[class_name] = []

        for index, source_path in enumerate(image_paths, start=1):
            output_path = (
                PROCESSED_DIR
                / class_name
                / f"{source_path.stem}.png"
            )

            width, height = convert_to_y_and_resize(
                source_path,
                output_path
            )

            prepared[class_name].append({
                "path": output_path.relative_to(
                    CALTECH_DIR.parent.parent
                ).as_posix(),
                "source": str(source_path),
                "width": width,
                "height": height,
            })

            if index % 100 == 0:
                print(f"  Processed {index}/{len(image_paths)}")

        print(
            f"  Completed: {len(prepared[class_name])} images"
        )

    return prepared


def create_splits(prepared_images):
    """Create three independent train/test splits."""

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    for split_number in range(1, NUM_SPLITS + 1):
        rng = np.random.default_rng(
            RANDOM_SEED + split_number - 1
        )

        train_items = []
        test_items = []

        for class_id, class_name in enumerate(CLASS_MAPPING):
            images = prepared_images[class_name]

            required = TRAIN_PER_CLASS + TEST_PER_CLASS

            if len(images) < required:
                raise ValueError(
                    f"{class_name} has only {len(images)} images; "
                    f"{required} are required."
                )

            indices = rng.permutation(len(images))
            selected_indices = indices[:required]

            train_indices = selected_indices[:TRAIN_PER_CLASS]
            test_indices = selected_indices[TRAIN_PER_CLASS:]

            for index in train_indices:
                train_items.append({
                    **images[int(index)],
                    "label": class_name,
                    "class_id": class_id,
                })

            for index in test_indices:
                test_items.append({
                    **images[int(index)],
                    "label": class_name,
                    "class_id": class_id,
                })

        rng.shuffle(train_items)
        rng.shuffle(test_items)

        split_data = {
            "split": split_number,
            "seed": RANDOM_SEED + split_number - 1,
            "class_mapping": CLASS_MAPPING,
            "train": train_items,
            "test": test_items,
        }

        output_path = (
            SPLITS_DIR / f"split_{split_number}.json"
        )

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(
                split_data,
                file,
                indent=2,
                ensure_ascii=False
            )

        print(f"\nSplit {split_number}:")
        print(f"  Train images: {len(train_items)}")
        print(f"  Test images : {len(test_items)}")
        print(f"  Saved to: {output_path}")


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Caltech-101...")
    dataset = Caltech101(
        root=str(CALTECH_DIR),
        target_type="category",
        download=False
    )

    print("Collecting selected categories...")
    selected_images = collect_class_images(dataset)

    print("\nSource image counts:")
    for class_name, images in selected_images.items():
        print(f"  {class_name:12s}: {len(images)}")

    print("\nPreprocessing images...")
    prepared_images = prepare_images(selected_images)

    print("\nCreating three independent splits...")
    create_splits(prepared_images)

    print("\nAll preprocessing steps completed.")


if __name__ == "__main__":
    main()
