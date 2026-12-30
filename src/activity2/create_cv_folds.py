
import json
from pathlib import Path
from collections import Counter

from sklearn.model_selection import StratifiedKFold

from src.config import PROJECT_ROOT, RANDOM_SEED


def main():
    # خواندن تصاویر آموزشی Split شماره 1
    split_path = (
        PROJECT_ROOT / "data/caltech101/splits/split_1.json"
    )

    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    train_samples = data["train"]

    # برچسب هر تصویر
    labels = [sample["label"] for sample in train_samples]

    # ساخت پنج Fold با حفظ نسبت کلاس‌ها
    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    folds = []

    for fold_number, (train_indices, val_indices) in enumerate(
        splitter.split(train_samples, labels),
        start=1
    ):
        fold_train = [
            train_samples[i] for i in train_indices
        ]

        fold_validation = [
            train_samples[i] for i in val_indices
        ]

        folds.append({
            "fold": fold_number,
            "train": fold_train,
            "validation": fold_validation
        })

        print(f"\nFold {fold_number}")
        print("Train images:", len(fold_train))
        print("Validation images:", len(fold_validation))

        print("Train class counts:")
        print(dict(sorted(Counter(
            x["label"] for x in fold_train
        ).items())))

        print("Validation class counts:")
        print(dict(sorted(Counter(
            x["label"] for x in fold_validation
        ).items())))

    # ذخیره Foldها
    output_path = (
        PROJECT_ROOT
        / "data/caltech101/folds_split_1.json"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "source_split": 1,
        "random_seed": RANDOM_SEED,
        "number_of_folds": 5,
        "folds": folds
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print("\nAll folds saved successfully.")
    print("Output:", output_path)


if __name__ == "__main__":
    main()
