import sys
import json
import csv
import numpy as np

from PIL import Image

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
    RANDOM_SEED,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SPLIT_NUMBER = int(sys.argv[1]) if len(sys.argv) > 1 else 1

IMAGE_HEIGHT = 140
IMAGE_WIDTH = 140

DEVICE = "cpu"

OUTPUT_DIR = PROJECT_ROOT / "results" / "activity2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load image as raw pixels
# --------------------------------------------------

def load_image(image_path):

    full_path = PROJECT_ROOT / image_path

    with Image.open(full_path) as image:
        image = image.convert("L")
        image_array = np.array(
            image,
            dtype=np.float32
        ) / 255.0

    # Resize every image to the same dimensions.
    image_resized = Image.fromarray(
        (image_array * 255).astype(np.uint8)
    ).resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        Image.Resampling.LANCZOS
    )

    image_array = np.array(
        image_resized,
        dtype=np.float32
    ) / 255.0

    # Flatten image into one feature vector.
    return image_array.flatten()


# --------------------------------------------------
# Load split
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
# Extract raw pixel features
# --------------------------------------------------

def extract_features(items, dataset_name):

    features = []
    labels = []

    for index, item in enumerate(items):

        feature_vector = load_image(item["path"])

        features.append(feature_vector)
        labels.append(item["label"])

        if (index + 1) % 25 == 0:
            print(
                f"{dataset_name}: "
                f"{index + 1}/{len(items)} images processed"
            )

    return np.asarray(features), np.asarray(labels)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Loading dataset split...")

    train_items, test_items = load_split()

    print("Train images:", len(train_items))
    print("Test images:", len(test_items))

    print("\nExtracting raw pixel features...")

    X_train, y_train = extract_features(
        train_items,
        "Train"
    )

    X_test, y_test = extract_features(
        test_items,
        "Test"
    )

    print("\nFeature shapes:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    # Standardization is fitted only on training data.
    print("\nStandardizing features...")

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("\nTraining Linear SVM...")

    classifier = SVC(
        kernel="linear",
        C=1.0,
        random_state=RANDOM_SEED,
    )

    classifier.fit(X_train, y_train)

    print("\nEvaluating on test data...")

    predictions = classifier.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions
    )

    print(f"\nRaw Pixels Test Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    print("\nConfusion Matrix:")
    print(matrix)

    # Save metrics.
    metrics_path = (
        OUTPUT_DIR
        / f"activity2_raw_pixels_split{SPLIT_NUMBER}_metrics.json"
    )

    metrics = {
        "split": SPLIT_NUMBER,
        "method": "Raw Pixels",
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # Save predictions.
    predictions_path = (
        OUTPUT_DIR
        / f"activity2_raw_pixels_split{SPLIT_NUMBER}_predictions.csv"
    )

    with open(
        predictions_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "true_label",
            "predicted_label",
        ])

        for true_label, predicted_label in zip(
            y_test,
            predictions
        ):
            writer.writerow([
                true_label,
                predicted_label,
            ])

    print("\nResults saved:")
    print(metrics_path)
    print(predictions_path)


if __name__ == "__main__":
    main()
