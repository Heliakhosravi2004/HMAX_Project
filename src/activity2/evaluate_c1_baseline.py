
import sys
import json
import csv
import numpy as np
import torch
import torch.nn.functional as F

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

from src.student_hmax import pool_1c


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SPLIT_NUMBER = int(sys.argv[1]) if len(sys.argv) > 1 else 1

DEVICE = "cpu"

POOL_SIZE = 8


# --------------------------------------------------
# Load image
# --------------------------------------------------

def load_image(sample):

    image_path = PROJECT_ROOT / sample["path"]

    from PIL import Image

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
# Load dataset split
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
# Extract C1 baseline features
# --------------------------------------------------

def extract_features(image_tensor, gabor_bank):

    with torch.no_grad():

        # S1 responses
        s1 = h.s1_response(
            image_tensor,
            gabor_bank
        )

        # Student implementation of C1
        c1 = pool_1c(
            s1[:len(GABOR_SCALES)],
            grids=C1_GRIDS,
            strides=C1_STRIDES,
        )

        # Convert every C1 band to a fixed spatial size.
        pooled_bands = []

        for band in c1:

            pooled = F.adaptive_avg_pool2d(
                band,
                output_size=(POOL_SIZE, POOL_SIZE)
            )

            pooled_bands.append(pooled)

        # Concatenate all bands.
        final_features = torch.cat(
            pooled_bands,
            dim=1
        )

    return final_features.flatten(start_dim=1).squeeze(0).cpu().numpy()


# --------------------------------------------------
# Extract features for complete dataset
# --------------------------------------------------

def extract_dataset_features(
    samples,
    gabor_bank,
    dataset_name
):

    all_features = []
    all_labels = []

    for index, sample in enumerate(samples):

        image_tensor = load_image(sample)

        features = extract_features(
            image_tensor,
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

    print("\nBuilding Gabor bank...")

    gabor_bank = h.serre2007_gabor_bank()

    print("\nExtracting C1 training features...")

    X_train, y_train = extract_dataset_features(
        train_samples,
        gabor_bank,
        "Train"
    )

    print("\nExtracting C1 testing features...")

    X_test, y_test = extract_dataset_features(
        test_samples,
        gabor_bank,
        "Test"
    )

    print("\nFeature shapes:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    # Standardization: fit only on training data.
    print("\nStandardizing features...")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Linear SVM
    print("\nTraining Linear SVM...")

    classifier = SVC(
        kernel="linear",
        C=1.0
    )

    classifier.fit(
        X_train_scaled,
        y_train
    )

    # Evaluation
    print("\nEvaluating on test data...")

    predictions = classifier.predict(X_test_scaled)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    report_text = classification_report(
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

    print("\nC1 Baseline Test Accuracy:", accuracy)

    print("\nClassification Report:")
    print(report_text)

    print("\nConfusion Matrix:")
    print(matrix)

    # Save metrics
    ACTIVITY2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = (
        ACTIVITY2_RESULTS_DIR
        / f"activity2_c1_baseline_split{SPLIT_NUMBER}_metrics.json"
    )

    results = {
        "split": SPLIT_NUMBER,
        "method": "C1 baseline",
        "pool_size": POOL_SIZE,
        "feature_count": int(X_train.shape[1]),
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

    # Save predictions
    predictions_path = (
        ACTIVITY2_RESULTS_DIR
        / f"activity2_c1_baseline_split{SPLIT_NUMBER}_predictions.csv"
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
