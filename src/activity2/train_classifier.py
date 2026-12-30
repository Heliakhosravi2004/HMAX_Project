import sys
import json
import csv
import numpy as np
import torch
from PIL import Image

import neurosush.hmax as h

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.config import (
    PROJECT_ROOT,
    CALTECH_DIR,
    ACTIVITY2_RESULTS_DIR,
    GABOR_SCALES,
    C1_GRIDS,
    C1_STRIDES,
    CLASS_NAMES,
)

from src.student_hmax import (
    pool_1c,
    rbf_2s,
    max_global_2c,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SPLIT_NUMBER = int(sys.argv[1]) if len(sys.argv) > 1 else 1

PATCH_SIZES = [4, 8, 12, 16]

N_PROTOTYPES = int(sys.argv[2]) if len(sys.argv) > 2 else 200
PROTOTYPES_PER_SIZE = N_PROTOTYPES // len(PATCH_SIZES)

if N_PROTOTYPES % len(PATCH_SIZES) != 0:
    raise ValueError("N must be divisible by the number of patch sizes.")

BETA = 0.001

DEVICE = "cpu"


# --------------------------------------------------
# Load image
# --------------------------------------------------

def load_image(sample):

    image_path = PROJECT_ROOT / sample["path"]

    with Image.open(image_path) as image:
        image_array = np.array(
            image.convert("L"),
            dtype=np.float32
        ) / 255.0

    image_tensor = torch.from_numpy(
        image_array
    ).unsqueeze(0).unsqueeze(0)

    return image_tensor.to(DEVICE)


# --------------------------------------------------
# Load training and testing split
# --------------------------------------------------

def load_split():

    split_path = (
        CALTECH_DIR
        / "splits"
        / f"split_{SPLIT_NUMBER}.json"
    )

    with open(split_path, "r", encoding="utf-8") as file:
        split_data = json.load(file)

    return split_data["train"], split_data["test"]


# --------------------------------------------------
# Load prototypes
# --------------------------------------------------

def load_prototypes():

    prototype_dir = (
        CALTECH_DIR / "prototypes"
        if SPLIT_NUMBER == 1
        else CALTECH_DIR / f"prototypes_split{SPLIT_NUMBER}"
    )

    prototypes_by_size = {}

    for patch_size in PATCH_SIZES:

        prototype_path = (
            prototype_dir / f"prototypes_{patch_size}.pt"
        )

        all_prototypes = torch.load(
            prototype_path,
            map_location=DEVICE
        )

        # Select equal numbers from the four patch sizes.
        prototypes = all_prototypes[
            :PROTOTYPES_PER_SIZE
        ]

        prototypes_by_size[patch_size] = prototypes

        print(
            f"Loaded {len(prototypes)} prototypes "
            f"for patch size {patch_size}"
        )

    return prototypes_by_size


# --------------------------------------------------
# Extract C2 features for one image
# --------------------------------------------------

def extract_features(
    image_tensor,
    prototypes_by_size,
    gabor_bank
):

    with torch.no_grad():

        # S1
        s1 = h.s1_response(
            image_tensor,
            gabor_bank
        )

        # C1
        c1 = pool_1c(
            s1[:len(GABOR_SCALES)],
            grids=C1_GRIDS,
            strides=C1_STRIDES,
        )

        features_by_size = []

        # S2 and C2 for each prototype size
        for patch_size in PATCH_SIZES:

            prototypes = prototypes_by_size[patch_size]

            s2_outputs = []

            for band in c1:

                height, width = band.shape[-2:]

                if height >= patch_size and width >= patch_size:

                    s2 = rbf_2s(
                        band,
                        prototypes,
                        beta=BETA
                    )

                    s2_outputs.append(s2)

            if not s2_outputs:
                raise RuntimeError(
                    f"No valid C1 band for patch size {patch_size}"
                )

            c2 = max_global_2c(s2_outputs)

            features_by_size.append(c2)

        # Concatenate all C2 feature vectors
        final_features = torch.cat(
            features_by_size,
            dim=1
        )

    return final_features.squeeze(0).cpu().numpy()


# --------------------------------------------------
# Extract features for a complete dataset
# --------------------------------------------------

def extract_dataset_features(
    samples,
    prototypes_by_size,
    gabor_bank,
    dataset_name
):

    all_features = []
    all_labels = []

    for index, sample in enumerate(samples):

        image_tensor = load_image(sample)

        features = extract_features(
            image_tensor,
            prototypes_by_size,
            gabor_bank
        )

        all_features.append(features)
        all_labels.append(sample["label"])

        if (index + 1) % 25 == 0:
            print(
                f"{dataset_name}: "
                f"{index + 1}/{len(samples)} images processed"
            )

    return (
        np.stack(all_features),
        np.array(all_labels)
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Loading dataset split...")

    train_samples, test_samples = load_split()

    print("Train images:", len(train_samples))
    print("Test images:", len(test_samples))

    print("\nLoading prototypes...")

    prototypes_by_size = load_prototypes()

    print("\nBuilding Gabor bank...")

    # Must match the bank used during prototype extraction.
    gabor_bank = h.serre2007_gabor_bank()

    print("\nExtracting training features...")

    X_train, y_train = extract_dataset_features(
        train_samples,
        prototypes_by_size,
        gabor_bank,
        "Train"
    )

    print("\nExtracting testing features...")

    X_test, y_test = extract_dataset_features(
        test_samples,
        prototypes_by_size,
        gabor_bank,
        "Test"
    )

    print("\nFeature shapes:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    # --------------------------------------------------
    # Standardization
    # --------------------------------------------------

    print("\nStandardizing features...")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    # Test data must not be used to fit the scaler.
    X_test_scaled = scaler.transform(X_test)

    # --------------------------------------------------
    # Train Linear SVM
    # --------------------------------------------------

    print("\nTraining Linear SVM...")

    classifier = SVC(
        kernel="linear",
        C=1.0
    )

    classifier.fit(
        X_train_scaled,
        y_train
    )

    # --------------------------------------------------
    # Test evaluation
    # --------------------------------------------------

    print("\nEvaluating on test data...")

    predictions = classifier.predict(X_test_scaled)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_NAMES
    )

    print("\nTest Accuracy:", accuracy)

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(matrix)

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    ACTIVITY2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = (
        ACTIVITY2_RESULTS_DIR
        / f"activity2_split{SPLIT_NUMBER}_N{N_PROTOTYPES}_metrics.json"
    )

    results = {
        "split": SPLIT_NUMBER,
        "N": N_PROTOTYPES,
        "beta": BETA,
        "classifier": "Linear SVM",
        "accuracy": float(accuracy),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            zero_division=0,
            output_dict=True
        ),
        "confusion_matrix": matrix.tolist(),
        "class_names": CLASS_NAMES,
    }

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    predictions_path = (
        ACTIVITY2_RESULTS_DIR
        / f"activity2_split{SPLIT_NUMBER}_N{N_PROTOTYPES}_predictions.csv"
    )

    with open(
        predictions_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "true_label",
            "predicted_label"
        ])

        for sample, true_label, predicted_label in zip(
            test_samples,
            y_test,
            predictions
        ):

            writer.writerow([
                sample["path"],
                true_label,
                predicted_label
            ])

    print("\nResults saved:")
    print(metrics_path)
    print(predictions_path)


if __name__ == "__main__":
    main()
