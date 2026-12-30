
import json
from pathlib import Path
from collections import Counter

from PIL import Image
from src.config import CALTECH_DIR

splits_dir = CALTECH_DIR / "splits"

for split_number in range(1, 4):
    split_path = splits_dir / f"split_{split_number}.json"

    with open(split_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    train = data["train"]
    test = data["test"]

    print(f"\nSplit {split_number}")
    print("Train:", len(train))
    print("Test :", len(test))

    print("Train classes:", dict(Counter(x["label"] for x in train)))
    print("Test classes :", dict(Counter(x["label"] for x in test)))

    sample_path = Path(train[0]["path"])
    image_path = Path(__file__).resolve().parent.parent / sample_path

    with Image.open(image_path) as image:
        print("Sample image size:", image.size)
        print("Sample image mode:", image.mode)
