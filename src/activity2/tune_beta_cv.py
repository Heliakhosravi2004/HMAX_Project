
import json
import csv
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms as transforms
import neurosush.hmax as h

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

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

# مقادیر آزمایشی Beta
BETA_VALUES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]

DEVICE = "cpu"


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


def extract_c1(image_tensor, bank):
    """محاسبه S1 و C1؛ مستقل از Beta."""

    s1 = h.s1_response(image_tensor, bank)

    c1 = pool_1c(
        s1,
        grids=GRIDS,
        strides=STRIDES,
    )

    return c1


def extract_features_for_beta(c1, prototype_sets, beta):
    """محاسبه S2 و C2 برای یک مقدار Beta."""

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
                    beta=beta,
                )

                s2_outputs.append(s2)

        c2 = max_global_2c(s2_outputs)
        features_by_size.append(c2)

    return torch.cat(features_by_size, dim=1).squeeze(0)


def extract_dataset_for_all_betas(
    samples,
    prototype_sets,
    bank,
    name,
):
    """
    برای هر تصویر:
    S1 و C1 یک بار محاسبه می‌شوند.
    سپس ویژگی‌ها برای تمام Betaها استخراج می‌شوند.
    """

    features_by_beta = {
        beta: [] for beta in BETA_VALUES
    }

    labels = []

    for index, sample in enumerate(samples):

        image_tensor = load_image(sample)

        # این قسمت فقط یک بار برای هر تصویر اجرا می‌شود.
        c1 = extract_c1(image_tensor, bank)

        # محاسبه ویژگی برای تمام Betaها
        for beta in BETA_VALUES:

            feature = extract_features_for_beta(
                c1,
                prototype_sets,
                beta,
            )

            features_by_beta[beta].append(feature)

        labels.append(sample["class_id"])

        if (index + 1) % 10 == 0:
            print(f"{name}: {index + 1}/{len(samples)}")

    features_by_beta = {
        beta: torch.stack(features)
        for beta, features in features_by_beta.items()
    }

    labels = torch.tensor(labels, dtype=torch.long)

    return features_by_beta, labels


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

    results_root = (
        PROJECT_ROOT / "results" / "activity2"
    )
    results_root.mkdir(parents=True, exist_ok=True)

    fold_scores = {
        beta: [] for beta in BETA_VALUES
    }

    for fold_data in folds_data["folds"]:

        fold_number = fold_data["fold"]

        print("\n" + "=" * 55)
        print(f"Processing Fold {fold_number}")

        # پروتوتایپ مخصوص همین Fold
        prototype_path = (
            prototype_root
            / f"fold_{fold_number}"
            / "prototypes_N200.pt"
        )

        prototype_sets = torch.load(
            prototype_path,
            map_location="cpu",
        )

        # استخراج ویژگی‌های Train برای همه Betaها
        print("\nExtracting Train features...")

        train_features, train_labels = (
            extract_dataset_for_all_betas(
                fold_data["train"],
                prototype_sets,
                bank,
                "Train",
            )
        )

        # استخراج ویژگی‌های Validation برای همه Betaها
        print("\nExtracting Validation features...")

        val_features, val_labels = (
            extract_dataset_for_all_betas(
                fold_data["validation"],
                prototype_sets,
                bank,
                "Validation",
            )
        )

        print("\nFeature shapes:")

        for beta in BETA_VALUES:
            print(
                f"Beta={beta}: "
                f"Train={tuple(train_features[beta].shape)}, "
                f"Validation={tuple(val_features[beta].shape)}"
            )

        # ارزیابی هر Beta
        print("\nBeta evaluation:")

        for beta in BETA_VALUES:

            X_train = train_features[beta].numpy()
            X_val = val_features[beta].numpy()

            y_train = train_labels.numpy()
            y_val = val_labels.numpy()

            # استانداردسازی فقط با Train همین Fold
            classifier = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(
                    kernel="linear",
                    C=1.0,
                )),
            ])

            classifier.fit(X_train, y_train)

            predictions = classifier.predict(X_val)

            accuracy = accuracy_score(
                y_val,
                predictions,
            )

            fold_scores[beta].append(accuracy)

            print(
                f"Beta={beta:<7} "
                f"Validation Accuracy={accuracy:.4f}"
            )

    # خلاصه نتایج پنج Fold
    print("\n" + "=" * 55)
    print("FINAL CROSS-VALIDATION RESULTS")
    print("=" * 55)

    summary = []

    for beta in BETA_VALUES:

        scores = fold_scores[beta]

        mean_accuracy = sum(scores) / len(scores)

        variance = sum(
            (score - mean_accuracy) ** 2
            for score in scores
        ) / len(scores)

        std_accuracy = variance ** 0.5

        summary.append({
            "beta": beta,
            "mean_accuracy": mean_accuracy,
            "std_accuracy": std_accuracy,
        })

        print(
            f"Beta={beta:<7} "
            f"Mean={mean_accuracy:.4f} "
            f"Std={std_accuracy:.4f}"
        )

    # انتخاب بهترین Beta بر اساس میانگین دقت
    best_result = max(
        summary,
        key=lambda item: item["mean_accuracy"],
    )

    print("\nBest Beta:")
    print("Beta:", best_result["beta"])
    print(
        "Mean Validation Accuracy:",
        round(best_result["mean_accuracy"], 4),
    )

    # ذخیره نتایج در CSV
    output_path = results_root / "beta_cv_results.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "beta",
                "mean_accuracy",
                "std_accuracy",
            ],
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    with torch.no_grad():
        main()
