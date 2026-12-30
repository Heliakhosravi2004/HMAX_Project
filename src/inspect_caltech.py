
from collections import Counter

from torchvision.datasets import Caltech101

from src.config import CALTECH_DIR, CLASS_NAMES


def main():
    print("Downloading / loading Caltech-101...")

    dataset = Caltech101(
        root=str(CALTECH_DIR),
        target_type="category",
        download=True
    )

    print("\nDataset loaded successfully.")
    print(f"Total images: {len(dataset)}")

    print("\nAvailable categories:")
    for category in dataset.categories:
        print(" -", category)

    # Count the number of images in each category.
    counts = Counter(dataset.y)

    print("\nSelected categories:")
    for class_name in CLASS_NAMES:
        if class_name not in dataset.categories:
            print(f"WARNING: Category not found: {class_name}")
            continue

        class_index = dataset.categories.index(class_name)
        print(
            f"{class_name:12s}: "
            f"{counts[class_index]} images"
        )

    # Inspect one sample image.
    print("\nInspecting one sample image...")
    image, label = dataset[0]

    print("Image type:", type(image))
    print("Image mode:", image.mode)
    print("Image size:", image.size)
    print("Label index:", label)
    print("Label name:", dataset.categories[label])


if __name__ == "__main__":
    main()
