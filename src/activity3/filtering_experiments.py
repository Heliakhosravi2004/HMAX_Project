
import sys
import json
import csv

import numpy as np
from scipy.ndimage import uniform_filter, median_filter

from src.config import RESULTS_DIR
from src.activity3 import noise_experiments as noise


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SPLIT_NUMBER = int(sys.argv[1]) if len(sys.argv) > 1 else 1

FILTER_NAMES = ["none", "mean", "median"]

GAUSSIAN_SIGMAS = noise.GAUSSIAN_SIGMAS
SALT_PEPPER_PROBS = noise.SALT_PEPPER_PROBS


# --------------------------------------------------
# Filtering
# --------------------------------------------------

def apply_filter(image, filter_name):

    if filter_name == "none":
        return image.copy()

    if filter_name == "mean":
        return uniform_filter(
            image,
            size=3,
            mode="reflect"
        ).astype(np.float32)

    if filter_name == "median":
        return median_filter(
            image,
            size=3,
            mode="reflect"
        ).astype(np.float32)

    raise ValueError(f"Unknown filter: {filter_name}")


# --------------------------------------------------
# Extract features from one image
# --------------------------------------------------

def extract_one_image_features(
    image,
    prototypes_by_size,
    gabor_bank
):

    raw = noise.extract_raw_features(image)

    c1, hmax = noise.extract_c1_hmax_features(
        image,
        prototypes_by_size,
        gabor_bank
    )

    return {
        "Raw Pixels": raw,
        "C1": c1,
        "HMAX": hmax,
    }


# --------------------------------------------------
# Evaluate one filtered condition
# --------------------------------------------------

def evaluate_condition(
    test_samples,
    noise_type,
    severity,
    filter_name,
    prototypes_by_size,
    gabor_bank,
    models,
):

    features = {
        "Raw Pixels": [],
        "C1": [],
        "HMAX": [],
    }

    labels = []

    for index, sample in enumerate(test_samples):

        image = noise.load_gray_image(sample)

        # Generate the same noise as the original
        # noise experiment, using identical seeds.
        if noise_type == "gaussian":

            rng = np.random.default_rng(
                noise.RANDOM_SEED
                + SPLIT_NUMBER * 100000
                + int(severity * 1000) * 1000
                + index
            )

            corrupted = noise.add_gaussian_noise(
                image,
                severity,
                rng
            )

        elif noise_type == "salt_pepper":

            rng = np.random.default_rng(
                noise.RANDOM_SEED
                + SPLIT_NUMBER * 200000
                + int(severity * 1000) * 1000
                + index
            )

            corrupted = noise.add_salt_pepper_noise(
                image,
                severity,
                rng
            )

        elif noise_type == "clean":

            corrupted = image

        else:
            raise ValueError(f"Unknown noise type: {noise_type}")

        # Apply selected filter
        processed = apply_filter(
            corrupted,
            filter_name
        )

        # Extract features
        image_features = extract_one_image_features(
            processed,
            prototypes_by_size,
            gabor_bank
        )

        for method in features:
            features[method].append(
                image_features[method]
            )

        labels.append(sample["label"])

        if (index + 1) % 25 == 0:
            print(
                f"{noise_type} {severity} | "
                f"{filter_name} | "
                f"{index + 1}/{len(test_samples)}"
            )

    features = {
        method: np.stack(values)
        for method, values in features.items()
    }

    return noise.evaluate_features(
        features,
        np.array(labels),
        models
    )


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    print("=" * 60)
    print(
        f"Activity 3 - Mean and Median Filtering | "
        f"Split {SPLIT_NUMBER}"
    )
    print("=" * 60)

    train_samples, test_samples = noise.load_split()

    print("Train:", len(train_samples))
    print("Test:", len(test_samples))

    print("\nLoading prototypes...")

    prototypes_by_size = noise.load_prototypes()

    print("\nBuilding Gabor bank...")

    gabor_bank = noise.h.serre2007_gabor_bank()

    # --------------------------------------------------
    # Train using clean images only
    # --------------------------------------------------

    print("\nExtracting clean training features...")

    train_features = noise.extract_dataset_features(
        train_samples,
        prototypes_by_size,
        gabor_bank,
        "Train"
    )

    y_train = train_features["labels"]

    print("\nTraining models on clean training data...")

    models = noise.train_models(
        train_features,
        y_train
    )

    # --------------------------------------------------
    # Evaluate clean baseline
    # --------------------------------------------------

    print("\nEvaluating clean test images...")

    clean_results = evaluate_condition(
        test_samples,
        "clean",
        0.0,
        "none",
        prototypes_by_size,
        gabor_bank,
        models
    )

    results = []

    results.append({
        "noise_type": "clean",
        "severity": 0.0,
        "filter": "none",
        **clean_results
    })

    print("\nClean baseline:")

    for method, accuracy in clean_results.items():
        print(f"{method}: {accuracy:.4f}")

    # --------------------------------------------------
    # Gaussian noise
    # --------------------------------------------------

    print("\n========== Gaussian Noise ==========")

    for sigma in GAUSSIAN_SIGMAS:

        for filter_name in FILTER_NAMES:

            print(
                f"\nGaussian sigma={sigma}, "
                f"filter={filter_name}"
            )

            accuracy = evaluate_condition(
                test_samples,
                "gaussian",
                sigma,
                filter_name,
                prototypes_by_size,
                gabor_bank,
                models
            )

            results.append({
                "noise_type": "gaussian",
                "severity": sigma,
                "filter": filter_name,
                **accuracy
            })

            for method, value in accuracy.items():
                print(f"{method}: {value:.4f}")

    # --------------------------------------------------
    # Salt-and-pepper noise
    # --------------------------------------------------

    print("\n========== Salt-and-Pepper Noise ==========")

    for probability in SALT_PEPPER_PROBS:

        for filter_name in FILTER_NAMES:

            print(
                f"\nSalt-pepper p={probability}, "
                f"filter={filter_name}"
            )

            accuracy = evaluate_condition(
                test_samples,
                "salt_pepper",
                probability,
                filter_name,
                prototypes_by_size,
                gabor_bank,
                models
            )

            results.append({
                "noise_type": "salt_pepper",
                "severity": probability,
                "filter": filter_name,
                **accuracy
            })

            for method, value in accuracy.items():
                print(f"{method}: {value:.4f}")

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    output_dir = (
        RESULTS_DIR
        / "activity3"
        / "filtering"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    json_path = (
        output_dir
        / f"filtering_results_split{SPLIT_NUMBER}.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "split": SPLIT_NUMBER,
                "filter_size": 3,
                "boundary_mode": "reflect",
                "beta": noise.BETA,
                "prototypes": 200,
                "results": results,
            },
            file,
            indent=2,
            ensure_ascii=False
        )

    csv_path = (
        output_dir
        / f"filtering_results_split{SPLIT_NUMBER}.csv"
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
                "filter",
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

    print("\nFiltering experiment completed.")


if __name__ == "__main__":
    main()
