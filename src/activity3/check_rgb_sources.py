import json
from pathlib import Path
from PIL import Image

from src.config import CALTECH_DIR


def main():
    for split_number in [1, 2, 3]:

        split_path = (
            CALTECH_DIR
            / "splits"
            / f"split_{split_number}.json"
        )

        with open(split_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        print(f"\n========== Split {split_number} ==========")

        for group_name in ["train", "test"]:

            samples = data[group_name]
            missing = 0

            for sample in samples:

                source_path = Path(sample["source"])

                if not source_path.exists():
                    missing += 1
                    continue

                with Image.open(source_path) as image:
                    if image.mode not in ["RGB", "RGBA"]:
                        print(
                            f"Unexpected mode: "
                            f"{image.mode} | {source_path}"
                        )

            print(
                f"{group_name}: {len(samples)} images | "
                f"missing RGB sources: {missing}"
            )

    print("\nSource verification completed.")


if __name__ == "__main__":
    main()