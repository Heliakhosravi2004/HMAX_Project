
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
import neurosush.hmax as h

from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

from src.config import (
    PROJECT_ROOT, CALTECH_DIR, ACTIVITY2_RESULTS_DIR,
    GABOR_SCALES, C1_GRIDS, C1_STRIDES, CLASS_NAMES,
)
from src.student_hmax import pool_1c, rbf_2s, max_global_2c


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SPLIT_NUMBER = int(sys.argv[1]) if len(sys.argv) > 1 else 1

SHIFT_PIXELS = 10
POOL_SIZE = 8
PATCH_SIZES = [4, 8, 12, 16]
N_PROTOTYPES = 200
PROTOTYPES_PER_SIZE = 50
BETA = 0.001

IMAGE_HEIGHT = 140
IMAGE_WIDTH = 140
DEVICE = "cpu"


# --------------------------------------------------
# Load data
# --------------------------------------------------

def load_split():
    split_path = CALTECH_DIR / "splits" / f"split_{SPLIT_NUMBER}.json"

    with open(split_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["train"], data["test"]


def load_gray_image(sample):
    image_path = PROJECT_ROOT / sample["path"]

    with Image.open(image_path) as image:
        array = np.array(
            image.convert("L"),
            dtype=np.float32
        ) / 255.0

    return array


def shift_image(array):
    """Move image 10 pixels to the right; fill empty area with black."""
    shifted = np.zeros_like(array)
    shifted[:, SHIFT_PIXELS:] = array[:, :-SHIFT_PIXELS]
    return shifted


def image_to_tensor(array):
    return torch.from_numpy(
        array.copy()
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)


# --------------------------------------------------
# Raw Pixels features
# --------------------------------------------------

def extract_raw_features(array):
    image_uint8 = np.clip(array * 255.0, 0, 255).astype(np.uint8)

    image = Image.fromarray(image_uint8)
    image = image.resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        Image.Resampling.LANCZOS
    )

    resized = np.asarray(image, dtype=np.float32) / 255.0

    return resized.flatten()


# --------------------------------------------------
# Load HMAX prototypes
# --------------------------------------------------

def load_prototypes():
    prototype_dir = (
        CALTECH_DIR / "prototypes"
        if SPLIT_NUMBER == 1
        else CALTECH_DIR / f"prototypes_split{SPLIT_NUMBER}"
    )

    prototypes_by_size = {}

    for patch_size in PATCH_SIZES:
        path = prototype_dir / f"prototypes_{patch_size}.pt"

        all_prototypes = torch.load(
            path,
            map_location=DEVICE
        )

        prototypes_by_size[patch_size] = all_prototypes[
            :PROTOTYPES_PER_SIZE
        ]

        print(
            f"Loaded {len(prototypes_by_size[patch_size])} "
            f"prototypes for patch size {patch_size}"
        )

    return prototypes_by_size


# --------------------------------------------------
# Extract C1 and HMAX features from one image
# --------------------------------------------------

def extract_c1_and_hmax(array, gabor_bank, prototypes_by_size):

    image_tensor = image_to_tensor(array)

    with torch.no_grad():

        # S1
        s1 = h.s1_response(image_tensor, gabor_bank)

        # C1
        c1 = pool_1c(
            s1[:len(GABOR_SCALES)],
            grids=C1_GRIDS,
            strides=C1_STRIDES
        )

        # 1C baseline: adaptive average pooling
        pooled_bands = [
            F.adaptive_avg_pool2d(
                band,
                output_size=(POOL_SIZE, POOL_SIZE)
            )
            for band in c1
        ]

        c1_features = torch.cat(
            pooled_bands,
            dim=1
        ).flatten(start_dim=1)

        # HMAX: S2 and C2
        features_by_size = []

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

        hmax_features = torch.cat(
            features_by_size,
            dim=1
        )

    return (
        c1_features.squeeze(0).cpu().numpy(),
        hmax_features.squeeze(0).cpu().numpy()
    )


# --------------------------------------------------
# Extract all three methods for a dataset
# --------------------------------------------------

def extract_dataset(samples, gabor_bank, prototypes_by_size,
                    dataset_name, make_shifted=False):

    raw_original = []
    c1_original = []
    hmax_original = []
    labels = []

    raw_shifted = []
    c1_shifted = []
    hmax_shifted = []

    for index, sample in enumerate(samples):

        image = load_gray_image(sample)

        # Original image
        raw_original.append(
            extract_raw_features(image)
        )

        c1_features, hmax_features = extract_c1_and_hmax(
            image, gabor_bank, prototypes_by_size
        )

        c1_original.append(c1_features)
        hmax_original.append(hmax_features)
        labels.append(sample["label"])

        # Shifted version: only needed for test data
        if make_shifted:
            shifted = shift_image(image)

            raw_shifted.append(
                extract_raw_features(shifted)
            )

            c1_shift, hmax_shift = extract_c1_and_hmax(
                shifted, gabor_bank, prototypes_by_size
            )

            c1_shifted.append(c1_shift)
            hmax_shifted.append(hmax_shift)

        if (index + 1) % 25 == 0:
            print(
                f"{dataset_name}: {index + 1}/{len(samples)} processed"
            )

    original = {
        "raw": np.stack(raw_original),
        "c1": np.stack(c1_original),
        "hmax": np.stack(hmax_original),
        "labels": np.array(labels),
    }

    if make_shifted:
        shifted_data = {
            "raw": np.stack(raw_shifted),
            "c1": np.stack(c1_shifted),
            "hmax": np.stack(hmax_shifted),
            "labels": np.array(labels),
        }
        return original, shifted_data

    return original


# --------------------------------------------------
# Train and evaluate one method
# --------------------------------------------------

def train_and_evaluate(method_name, X_train, y_train,
                       X_test, X_shifted, y_test):

    print(f"\n========== {method_name} ==========")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_shifted_scaled = scaler.transform(X_shifted)

    classifier = SVC(
        kernel="linear",
        C=1.0
    )

    classifier.fit(X_train_scaled, y_train)

    pred_original = classifier.predict(X_test_scaled)
    pred_shifted = classifier.predict(X_shifted_scaled)

    acc_original = accuracy_score(y_test, pred_original)
    acc_shifted = accuracy_score(y_test, pred_shifted)

    drop = acc_original - acc_shifted

    print(f"Original accuracy: {acc_original:.4f}")
    print(f"Shifted accuracy:  {acc_shifted:.4f}")
    print(f"Accuracy drop:     {drop:.4f}")
    print(f"Drop in points:    {drop * 100:.2f}")

    return {
        "original_accuracy": float(acc_original),
        "shifted_accuracy": float(acc_shifted),
        "accuracy_drop": float(drop),
    }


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
    gabor_bank = h.serre2007_gabor_bank()

    # Train: original images only
    print("\nExtracting training features...")
    train_data = extract_dataset(
        train_samples,
        gabor_bank,
        prototypes_by_size,
        "Train",
        make_shifted=False
    )

    # Test: original and shifted versions
    print("\nExtracting original and shifted test features...")
    test_original, test_shifted = extract_dataset(
        test_samples,
        gabor_bank,
        prototypes_by_size,
        "Test",
        make_shifted=True
    )

    print("\nFeature dimensions:")
    for method in ["raw", "c1", "hmax"]:
        print(
            f"{method}: train={train_data[method].shape}, "
            f"test={test_original[method].shape}"
        )

    results = {
        "split": SPLIT_NUMBER,
        "shift_pixels": SHIFT_PIXELS,
        "shift_direction": "right",
        "training_data": "original images only",
        "methods": {}
    }

    for method in ["raw", "c1", "hmax"]:

        results["methods"][method] = train_and_evaluate(
            method,
            train_data[method],
            train_data["labels"],
            test_original[method],
            test_shifted[method],
            test_original["labels"]
        )

    # Save results
    ACTIVITY2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        ACTIVITY2_RESULTS_DIR /
        f"activity2_shift_all_split{SPLIT_NUMBER}.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nAll results saved to:")
    print(output_path)


if __name__ == "__main__":
    main()
