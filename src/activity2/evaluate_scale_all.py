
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
    GABOR_SCALES, C1_GRIDS, C1_STRIDES,
)

from src.student_hmax import pool_1c, rbf_2s, max_global_2c


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SPLIT_NUMBER = int(sys.argv[1]) if len(sys.argv) > 1 else 1

SCALE_FACTORS = [0.8, 1.2]

POOL_SIZE = 8
PATCH_SIZES = [4, 8, 12, 16]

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


# --------------------------------------------------
# Scale transformation
# --------------------------------------------------

def scale_image(array, scale_factor):
    """
    Scale image around its center while keeping
    the original canvas dimensions.

    scale < 1: resize smaller and pad with black.
    scale > 1: resize larger and crop the center.
    """

    original_height, original_width = array.shape

    new_height = max(1, round(original_height * scale_factor))
    new_width = max(1, round(original_width * scale_factor))

    image_uint8 = np.clip(
        array * 255.0, 0, 255
    ).astype(np.uint8)

    image = Image.fromarray(image_uint8)

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Smaller image: place it in the center of a black canvas.
    if scale_factor < 1.0:

        canvas = Image.new(
            "L",
            (original_width, original_height),
            color=0
        )

        left = (original_width - new_width) // 2
        top = (original_height - new_height) // 2

        canvas.paste(resized, (left, top))

        result = canvas

    # Larger image: crop around the center.
    else:

        left = (new_width - original_width) // 2
        top = (new_height - original_height) // 2

        result = resized.crop((
            left,
            top,
            left + original_width,
            top + original_height
        ))

    return np.asarray(
        result,
        dtype=np.float32
    ) / 255.0


def image_to_tensor(array):

    return torch.from_numpy(
        array.copy()
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)


# --------------------------------------------------
# Raw Pixels features
# --------------------------------------------------

def extract_raw_features(array):

    image_uint8 = np.clip(
        array * 255.0, 0, 255
    ).astype(np.uint8)

    image = Image.fromarray(image_uint8)

    image = image.resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        Image.Resampling.LANCZOS
    )

    resized = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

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

        # 1C features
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
# Extract features for a dataset
# --------------------------------------------------

def extract_dataset(samples, gabor_bank, prototypes_by_size,
                    dataset_name, make_scaled=False):

    raw_original = []
    c1_original = []
    hmax_original = []

    scaled_features = {
        scale: {
            "raw": [],
            "c1": [],
            "hmax": []
        }
        for scale in SCALE_FACTORS
    }

    labels = []

    for index, sample in enumerate(samples):

        image = load_gray_image(sample)

        # Original image
        raw_original.append(
            extract_raw_features(image)
        )

        c1_features, hmax_features = extract_c1_and_hmax(
            image,
            gabor_bank,
            prototypes_by_size
        )

        c1_original.append(c1_features)
        hmax_original.append(hmax_features)

        labels.append(sample["label"])

        # Scaled versions: test data only
        if make_scaled:

            for scale in SCALE_FACTORS:

                scaled = scale_image(image, scale)

                scaled_features[scale]["raw"].append(
                    extract_raw_features(scaled)
                )

                c1_scaled, hmax_scaled = extract_c1_and_hmax(
                    scaled,
                    gabor_bank,
                    prototypes_by_size
                )

                scaled_features[scale]["c1"].append(c1_scaled)
                scaled_features[scale]["hmax"].append(hmax_scaled)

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

    if make_scaled:

        scaled_data = {}

        for scale in SCALE_FACTORS:

            scaled_data[scale] = {
                method: np.stack(scaled_features[scale][method])
                for method in ["raw", "c1", "hmax"]
            }

            scaled_data[scale]["labels"] = np.array(labels)

        return original, scaled_data

    return original


# --------------------------------------------------
# Train and evaluate
# --------------------------------------------------

def train_and_evaluate(method_name, X_train, y_train,
                       X_test_original, scaled_test_data, y_test):

    print(f"\n========== {method_name} ==========")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_original_scaled = scaler.transform(X_test_original)

    classifier = SVC(
        kernel="linear",
        C=1.0
    )

    classifier.fit(X_train_scaled, y_train)

    pred_original = classifier.predict(X_test_original_scaled)

    acc_original = accuracy_score(
        y_test,
        pred_original
    )

    print(f"Original accuracy: {acc_original:.4f}")

    method_results = {
        "original_accuracy": float(acc_original),
        "scaled": {}
    }

    for scale in SCALE_FACTORS:

        X_scaled = scaler.transform(
            scaled_test_data[scale][method_name]
        )

        predictions = classifier.predict(X_scaled)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        drop = acc_original - accuracy

        print(f"\nScale {scale}:")

        print(f"Accuracy:     {accuracy:.4f}")
        print(f"Accuracy drop: {drop:.4f}")
        print(f"Drop in points: {drop * 100:.2f}")

        method_results["scaled"][str(scale)] = {
            "accuracy": float(accuracy),
            "accuracy_drop": float(drop)
        }

    return method_results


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

    # Training: original images only
    print("\nExtracting training features...")

    train_data = extract_dataset(
        train_samples,
        gabor_bank,
        prototypes_by_size,
        "Train",
        make_scaled=False
    )

    # Testing: original, 0.8 and 1.2
    print("\nExtracting original and scaled test features...")

    test_original, test_scaled = extract_dataset(
        test_samples,
        gabor_bank,
        prototypes_by_size,
        "Test",
        make_scaled=True
    )

    print("\nFeature dimensions:")

    for method in ["raw", "c1", "hmax"]:

        print(
            f"{method}: train={train_data[method].shape}, "
            f"test={test_original[method].shape}"
        )

    results = {
        "split": SPLIT_NUMBER,
        "scale_factors": SCALE_FACTORS,
        "training_data": "original images only",
        "scale_method": (
            "centered resize; black padding for scale < 1 "
            "and center crop for scale > 1"
        ),
        "methods": {}
    }

    for method in ["raw", "c1", "hmax"]:

        results["methods"][method] = train_and_evaluate(
            method,
            train_data[method],
            train_data["labels"],
            test_original[method],
            test_scaled,
            test_original["labels"]
        )

    # Save results
    ACTIVITY2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        ACTIVITY2_RESULTS_DIR /
        f"activity2_scale_all_split{SPLIT_NUMBER}.json"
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
