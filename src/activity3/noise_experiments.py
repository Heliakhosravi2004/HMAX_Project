
import sys
import json
import csv

import numpy as np
import torch
import torch.nn.functional as F
import neurosush.hmax as h

from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

from src.config import (
    PROJECT_ROOT,
    CALTECH_DIR,
    RESULTS_DIR,
    GABOR_SCALES,
    C1_GRIDS,
    C1_STRIDES,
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
PROTOTYPES_PER_SIZE = 50
BETA = 0.001

POOL_SIZE = 8
DEVICE = "cpu"

GAUSSIAN_SIGMAS = [0.05, 0.1, 0.2]
SALT_PEPPER_PROBS = [0.02, 0.05, 0.1]

RANDOM_SEED = 42


# --------------------------------------------------
# Load data
# --------------------------------------------------

def load_split():

    split_path = (
        CALTECH_DIR
        / "splits"
        / f"split_{SPLIT_NUMBER}.json"
    )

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

        prototypes_by_size[patch_size] = (
            all_prototypes[:PROTOTYPES_PER_SIZE]
        )

    return prototypes_by_size


# --------------------------------------------------
# Image tensor
# --------------------------------------------------

def to_tensor(image_array):

    return torch.from_numpy(
        image_array.copy()
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)


# --------------------------------------------------
# Raw Pixels features
# --------------------------------------------------

def extract_raw_features(image_array):

    image = Image.fromarray(
        np.clip(image_array * 255.0, 0, 255).astype(np.uint8)
    )

    image = image.resize(
        (140, 140),
        Image.Resampling.LANCZOS
    )

    return (
        np.asarray(image, dtype=np.float32) / 255.0
    ).flatten()


# --------------------------------------------------
# C1 and HMAX features
# --------------------------------------------------

def extract_c1_hmax_features(
    image_array,
    prototypes_by_size,
    gabor_bank
):

    image_tensor = to_tensor(image_array)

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
            strides=C1_STRIDES
        )

        # C1 baseline: adaptive average pooling
        c1_features = []

        for band in c1:

            pooled = F.adaptive_avg_pool2d(
                band,
                (POOL_SIZE, POOL_SIZE)
            )

            c1_features.append(pooled)

        c1_features = torch.cat(
            c1_features,
            dim=1
        ).flatten(start_dim=1)

        # HMAX: S2 and C2
        hmax_features = []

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

            hmax_features.append(c2)

        hmax_features = torch.cat(
            hmax_features,
            dim=1
        )

    return (
        c1_features.squeeze(0).cpu().numpy(),
        hmax_features.squeeze(0).cpu().numpy()
    )


# --------------------------------------------------
# Noise generation
# --------------------------------------------------

def add_gaussian_noise(image, sigma, rng):

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=image.shape
    ).astype(np.float32)

    noisy = image + noise

    return np.clip(noisy, 0.0, 1.0)


def add_salt_pepper_noise(image, probability, rng):

    noisy = image.copy()

    random_values = rng.random(image.shape)

    pepper_mask = random_values < (probability / 2.0)

    salt_mask = (
        (random_values >= probability / 2.0)
        & (random_values < probability)
    )

    noisy[pepper_mask] = 0.0
    noisy[salt_mask] = 1.0

    return noisy


# --------------------------------------------------
# Extract features for a dataset
# --------------------------------------------------

def extract_dataset_features(
    samples,
    prototypes_by_size,
    gabor_bank,
    dataset_name
):

    raw_features = []
    c1_features = []
    hmax_features = []
    labels = []

    for index, sample in enumerate(samples):

        image = load_gray_image(sample)

        raw = extract_raw_features(image)

        c1, hmax = extract_c1_hmax_features(
            image,
            prototypes_by_size,
            gabor_bank
        )

        raw_features.append(raw)
        c1_features.append(c1)
        hmax_features.append(hmax)
        labels.append(sample["label"])

        if (index + 1) % 25 == 0:
            print(
                f"{dataset_name}: "
                f"{index + 1}/{len(samples)}"
            )

    return {
        "Raw Pixels": np.stack(raw_features),
        "C1": np.stack(c1_features),
        "HMAX": np.stack(hmax_features),
        "labels": np.array(labels),
    }


# --------------------------------------------------
# Train models on clean training data
# --------------------------------------------------

def train_models(train_features, y_train):

    models = {}

    for method in ["Raw Pixels", "C1", "HMAX"]:

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            train_features[method]
        )

        classifier = SVC(
            kernel="linear",
            C=1.0
        )

        classifier.fit(
            X_train_scaled,
            y_train
        )

        models[method] = {
            "scaler": scaler,
            "classifier": classifier,
        }

    return models


# --------------------------------------------------
# Evaluate one condition
# --------------------------------------------------

def evaluate_features(features, labels, models):

    accuracies = {}

    for method in ["Raw Pixels", "C1", "HMAX"]:

        scaler = models[method]["scaler"]
        classifier = models[method]["classifier"]

        X_scaled = scaler.transform(features[method])

        predictions = classifier.predict(X_scaled)

        accuracies[method] = float(
            accuracy_score(labels, predictions)
        )

    return accuracies


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    print("=" * 55)
    print(f"Activity 3 - Noise experiments | Split {SPLIT_NUMBER}")
    print("=" * 55)

    train_samples, test_samples = load_split()

    print("Train:", len(train_samples))
    print("Test:", len(test_samples))

    print("\nLoading prototypes...")

    prototypes_by_size = load_prototypes()

    print("\nBuilding Gabor bank...")

    gabor_bank = h.serre2007_gabor_bank()

    # --------------------------------------------------
    # Clean training features
    # --------------------------------------------------

    print("\nExtracting CLEAN training features...")

    train_features = extract_dataset_features(
        train_samples,
        prototypes_by_size,
        gabor_bank,
        "Train"
    )

    y_train = train_features["labels"]

    # --------------------------------------------------
    # Train models only once on clean data
    # --------------------------------------------------

    print("\nTraining models on clean training data...")

    models = train_models(
        train_features,
        y_train
    )

    # --------------------------------------------------
    # Clean test baseline
    # --------------------------------------------------

    print("\nExtracting CLEAN test features...")

    clean_test_features = extract_dataset_features(
        test_samples,
        prototypes_by_size,
        gabor_bank,
        "Clean Test"
    )

    y_test = clean_test_features["labels"]

    results = []

    clean_accuracy = evaluate_features(
        clean_test_features,
        y_test,
        models
    )

    results.append({
        "noise_type": "clean",
        "severity": 0.0,
        **clean_accuracy
    })

    print("\nClean accuracy:")

    for method, accuracy in clean_accuracy.items():
        print(f"{method}: {accuracy:.4f}")

    # --------------------------------------------------
    # Gaussian noise
    # --------------------------------------------------

    print("\n========== Gaussian Noise ==========")

    for sigma in GAUSSIAN_SIGMAS:

        print(f"\nGaussian sigma = {sigma}")

        noisy_features = {
            "Raw Pixels": [],
            "C1": [],
            "HMAX": [],
        }

        for index, sample in enumerate(test_samples):

            image = load_gray_image(sample)

            rng = np.random.default_rng(
                RANDOM_SEED
                + SPLIT_NUMBER * 100000
                + int(sigma * 1000) * 1000
                + index
            )

            noisy_image = add_gaussian_noise(
                image,
                sigma,
                rng
            )

            raw = extract_raw_features(noisy_image)

            c1, hmax = extract_c1_hmax_features(
                noisy_image,
                prototypes_by_size,
                gabor_bank
            )

            noisy_features["Raw Pixels"].append(raw)
            noisy_features["C1"].append(c1)
            noisy_features["HMAX"].append(hmax)

            if (index + 1) % 25 == 0:
                print(
                    f"Gaussian {sigma}: "
                    f"{index + 1}/{len(test_samples)}"
                )

        noisy_features = {
            key: np.stack(value)
            for key, value in noisy_features.items()
        }

        accuracy = evaluate_features(
            noisy_features,
            y_test,
            models
        )

        results.append({
            "noise_type": "gaussian",
            "severity": sigma,
            **accuracy
        })

        for method, value in accuracy.items():
            print(f"{method}: {value:.4f}")

    # --------------------------------------------------
    # Salt-and-pepper noise
    # --------------------------------------------------

    print("\n========== Salt-and-Pepper Noise ==========")

    for probability in SALT_PEPPER_PROBS:

        print(f"\nSalt-pepper probability = {probability}")

        noisy_features = {
            "Raw Pixels": [],
            "C1": [],
            "HMAX": [],
        }

        for index, sample in enumerate(test_samples):

            image = load_gray_image(sample)

            rng = np.random.default_rng(
                RANDOM_SEED
                + SPLIT_NUMBER * 200000
                + int(probability * 1000) * 1000
                + index
            )

            noisy_image = add_salt_pepper_noise(
                image,
                probability,
                rng
            )

            raw = extract_raw_features(noisy_image)

            c1, hmax = extract_c1_hmax_features(
                noisy_image,
                prototypes_by_size,
                gabor_bank
            )

            noisy_features["Raw Pixels"].append(raw)
            noisy_features["C1"].append(c1)
            noisy_features["HMAX"].append(hmax)

            if (index + 1) % 25 == 0:
                print(
                    f"Salt-pepper {probability}: "
                    f"{index + 1}/{len(test_samples)}"
                )

        noisy_features = {
            key: np.stack(value)
            for key, value in noisy_features.items()
        }

        accuracy = evaluate_features(
            noisy_features,
            y_test,
            models
        )

        results.append({
            "noise_type": "salt_pepper",
            "severity": probability,
            **accuracy
        })

        for method, value in accuracy.items():
            print(f"{method}: {value:.4f}")

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    output_dir = RESULTS_DIR / "activity3" / "noise"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = (
        output_dir
        / f"noise_results_split{SPLIT_NUMBER}.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "split": SPLIT_NUMBER,
                "beta": BETA,
                "prototypes": 200,
                "results": results,
            },
            file,
            indent=2,
            ensure_ascii=False
        )

    csv_path = (
        output_dir
        / f"noise_results_split{SPLIT_NUMBER}.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "noise_type",
                "severity",
                "Raw Pixels",
                "C1",
                "HMAX",
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved:")
    print(json_path)
    print(csv_path)

    print("\nNoise experiment completed.")


if __name__ == "__main__":
    main()
