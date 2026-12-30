
import json


import torch
from PIL import Image
import torchvision.transforms as transforms
import neurosush.hmax as h

from src.config import (
    PROJECT_ROOT,
    GABOR_SCALES,
    GABOR_GAMMA,
)
from src.student_hmax import (
    pool_1c,
    rbf_2s,
    max_global_2c,
)


PATCH_SIZES = [4, 8, 12, 16]
GRIDS = [8, 10, 12, 14]
STRIDES = [4, 5, 6, 7]

# مقدار موقت برای آزمایش؛ مقدار نهایی با CV انتخاب می‌شود.
BETA = 0.05


def build_gabor_bank():
    return h.gabor_bank(
        sizes=GABOR_SCALES,
        wavelengths=[3.5, 4.6, 5.6, 6.8, 7.9, 9.1, 10.3, 11.5],
        sigmas=[2.8, 3.6, 4.5, 5.4, 6.3, 7.3, 8.2, 9.2],
        thetas=h.SERRE2007_THETAS,
        gamma=GABOR_GAMMA,
    )


def load_image(sample):
    image_path = PROJECT_ROOT / sample["path"]
    image = Image.open(image_path).convert("L")
    return transforms.ToTensor()(image).unsqueeze(0)


def extract_one_image(image_tensor, prototype_sets, bank):

    with torch.no_grad():

        s1 = h.s1_response(image_tensor, bank)

        c1 = pool_1c(
            s1,
            grids=GRIDS,
            strides=STRIDES,
        )

        features_by_size = []

        for patch_size in PATCH_SIZES:

            prototypes = prototype_sets[patch_size]
            s2_outputs = []

            for band in c1:

                height, width = band.shape[-2:]

                if height >= patch_size and width >= patch_size:

                    s2 = rbf_2s(
                        band,
                        prototypes,
                        beta=BETA,
                    )

                    s2_outputs.append(s2)

            c2 = max_global_2c(s2_outputs)
            features_by_size.append(c2)

        return torch.cat(
            features_by_size,
            dim=1
        ).squeeze(0)


def extract_dataset_features(samples, prototype_sets, bank, name):
    all_features = []
    all_labels = []

    for index, sample in enumerate(samples):
        image_tensor = load_image(sample)

        feature = extract_one_image(
            image_tensor,
            prototype_sets,
            bank,
        )

        all_features.append(feature)
        all_labels.append(sample["class_id"])

        if (index + 1) % 10 == 0:
            print(f"{name}: {index + 1}/{len(samples)}")

    return (
        torch.stack(all_features),
        torch.tensor(all_labels, dtype=torch.long),
    )


def main():
    folds_path = (
        PROJECT_ROOT / "data/caltech101/folds_split_1.json"
    )

    with open(folds_path, "r", encoding="utf-8") as f:
        folds_data = json.load(f)

    bank = build_gabor_bank()

    prototype_root = (
        PROJECT_ROOT / "data/caltech101/cv_prototypes"
    )

    output_root = (
        PROJECT_ROOT / "data/caltech101/cv_features"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    for fold_data in folds_data["folds"]:
        fold_number = fold_data["fold"]

        print("\n" + "=" * 50)
        print(f"Extracting features for Fold {fold_number}")

        # بارگذاری پروتوتایپ‌های مخصوص همین Fold
        prototype_path = (
            prototype_root
            / f"fold_{fold_number}"
            / "prototypes_N200.pt"
        )

        prototype_sets = torch.load(
            prototype_path,
            map_location="cpu",
        )

        # استخراج ویژگی از Train
        train_features, train_labels = extract_dataset_features(
            fold_data["train"],
            prototype_sets,
            bank,
            "Train",
        )

        # استخراج ویژگی از Validation
        val_features, val_labels = extract_dataset_features(
            fold_data["validation"],
            prototype_sets,
            bank,
            "Validation",
        )

        print("\nFeature shapes:")
        print("Train:", tuple(train_features.shape))
        print("Validation:", tuple(val_features.shape))

        # بررسی دامنه C2 برای چهار اندازه Patch
        print("\nC2 response ranges (provisional beta):")

        start = 0
        for patch_size in PATCH_SIZES:
            count = prototype_sets[patch_size].shape[0]
            end = start + count
            
            train_part = train_features[:, start:end]
            val_part = val_features[:, start:end]
            
            print(
                f"Patch {patch_size}x{patch_size}: "
                f"Train mean={train_part.mean().item():.6f}, "
                f"Train min={train_part.min().item():.6f}, "
                f"Train max={train_part.max().item():.6f}, "
                f"Validation mean={val_part.mean().item():.6f}"
            )
            
            start = end

        # ذخیره ویژگی‌های خام؛ هنوز استانداردسازی انجام نمی‌شود.
        output_path = (
            output_root / f"fold_{fold_number}_N200.pt"
        )

        torch.save(
            {
                "fold": fold_number,
                "beta": BETA,
                "patch_sizes": PATCH_SIZES,
                "train_features": train_features,
                "train_labels": train_labels,
                "validation_features": val_features,
                "validation_labels": val_labels,
            },
            output_path,
        )

        print("Saved:", output_path)

    print("\nAll Fold features extracted successfully.")


if __name__ == "__main__":
    main()
