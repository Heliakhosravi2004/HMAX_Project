
import tarfile
from pathlib import Path

from src.config import CALTECH_DIR


def main():
    dataset_root = CALTECH_DIR / "caltech101"

    image_archive = dataset_root / "101_ObjectCategories.tar.gz"
    annotation_archive = dataset_root / "Annotations.tar"

    if not image_archive.exists():
        raise FileNotFoundError(image_archive)

    if not annotation_archive.exists():
        raise FileNotFoundError(annotation_archive)

    print("Dataset destination:", dataset_root)

    print("\nExtracting image categories...")
    with tarfile.open(image_archive, "r:gz") as archive:
        archive.extractall(dataset_root, filter="data")

    print("Image categories extracted.")

    print("\nExtracting annotations...")
    with tarfile.open(annotation_archive, "r:") as archive:
        archive.extractall(dataset_root, filter="data")

    print("Annotations extracted.")

    print("\nChecking extracted folders:")
    for folder in [
        dataset_root / "101_ObjectCategories",
        dataset_root / "Annotations",
    ]:
        print(f"{folder.name}: {folder.exists()}")

    print("\nExtraction completed successfully.")


if __name__ == "__main__":
    main()
