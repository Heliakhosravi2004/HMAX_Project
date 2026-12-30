
from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import neurosush.hmax as h

from src.config import (
    SYNTHETIC_DIR,
    RESULTS_DIR,
    GABOR_SCALES,
    C1_GRIDS,
    C1_STRIDES,
)

from src.student_hmax import pool_1c


# --------------------------------------------------
# 1. Load synthetic images
# --------------------------------------------------

def load_synthetic_image(keyword):
    """
    Load a synthetic .npy image whose filename
    contains the requested keyword.
    """

    files = list(Path(SYNTHETIC_DIR).glob("*.npy"))

    matches = [
        path for path in files
        if keyword.lower() in path.stem.lower()
    ]

    if not matches:
        available = [path.name for path in files]

        raise FileNotFoundError(
            f"No image containing '{keyword}' was found.\n"
            f"Available files: {available}"
        )

    image = np.load(matches[0])
    image = np.asarray(image, dtype=np.float32)

    # Convert RGB images to grayscale if necessary.
    if image.ndim == 3:
        if image.shape[-1] in (3, 4):
            image = image[..., :3].mean(axis=-1)
        elif image.shape[0] in (3, 4):
            image = image[:3].mean(axis=0)

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale image, got {image.shape}"
        )

    # Convert images stored in the 0..255 range to 0..1.
    if image.max() > 1.0:
        image = image / 255.0

    image = torch.from_numpy(image).float()
    image = image.unsqueeze(0).unsqueeze(0)

    if image.shape[-2:] != (128, 128):
        raise ValueError(
            f"Expected image size 128x128, got {image.shape[-2:]}"
        )

    return image


# --------------------------------------------------
# 2. Build the Gabor bank and calculate S1/C1
# --------------------------------------------------

def build_gabor_bank():
    """
    Use the first eight scales of the library's
    Serre 2007 Gabor bank.
    """

    bank = h.serre2007_gabor_bank()

    if len(bank) < len(GABOR_SCALES):
        raise ValueError(
            "The Gabor bank contains fewer scales than expected."
        )

    return bank[:len(GABOR_SCALES)]


def calculate_features(image, bank):
    """
    Calculate S1 and our own implementation of C1.
    """

    with torch.no_grad():
        s1 = h.s1_response(image, bank)

        c1 = pool_1c(
            s1,
            C1_GRIDS,
            C1_STRIDES
        )

    return s1, c1


# --------------------------------------------------
# 3. Pearson correlation between feature maps
# --------------------------------------------------

def pearson_correlation(map_a, map_b):
    """
    Calculate Pearson correlation between two maps.
    The maps are compared without spatial alignment.
    """

    a = map_a.detach().cpu().numpy().astype(np.float64).ravel()
    b = map_b.detach().cpu().numpy().astype(np.float64).ravel()

    a = a - a.mean()
    b = b - b.mean()

    denominator = np.sqrt(
        np.sum(a ** 2) * np.sum(b ** 2)
    )

    if denominator < 1e-12:
        return 0.0

    return float(np.sum(a * b) / denominator)


def compare_feature_sets(original_features, transformed_features):
    """
    Calculate the mean correlation across all
    corresponding scales/bands and orientations.
    """

    if len(original_features) != len(transformed_features):
        raise ValueError("Feature-set lengths do not match.")

    correlations = []

    for original_map, transformed_map in zip(
        original_features,
        transformed_features
    ):
        if original_map.shape != transformed_map.shape:
            raise ValueError("Feature-map shapes do not match.")

        # Compare each orientation channel separately.
        for channel in range(original_map.shape[1]):
            corr = pearson_correlation(
                original_map[0, channel],
                transformed_map[0, channel]
            )

            correlations.append(corr)

    return float(np.mean(correlations))


# --------------------------------------------------
# 4. Shift the bar perpendicular to its direction
# --------------------------------------------------

def shift_image(image, shift, orientation):
    """
    Horizontal bar: shift vertically.
    Vertical bar: shift horizontally.

    Empty areas are filled with zero.
    """

    _, _, height, width = image.shape

    shifted = torch.zeros_like(image)

    if orientation == "horizontal":
        # Move the horizontal bar downward.
        if shift == 0:
            return image.clone()

        shifted[:, :, shift:, :] = image[:, :, :height-shift, :]

    elif orientation == "vertical":
        # Move the vertical bar to the right.
        if shift == 0:
            return image.clone()

        shifted[:, :, :, shift:] = image[:, :, :, :width-shift]

    else:
        raise ValueError("Unknown orientation.")

    return shifted


# --------------------------------------------------
# 5. Resize the bar and keep the canvas at 128x128
# --------------------------------------------------

def scale_image(image, factor):
    """
    Resize the image around its center.
    The final canvas always remains 128x128.

    Smaller objects are centered with zero padding.
    Larger objects are center-cropped.
    """

    if factor == 1.0:
        return image.clone()

    _, _, height, width = image.shape

    new_height = max(1, round(height * factor))
    new_width = max(1, round(width * factor))

    resized = F.interpolate(
        image,
        size=(new_height, new_width),
        mode="bilinear",
        align_corners=False,
        antialias=True
    )

    canvas = torch.zeros_like(image)

    # Source coordinates: crop if resized image is larger.
    src_y = max(0, (new_height - height) // 2)
    src_x = max(0, (new_width - width) // 2)

    # Destination coordinates: center if resized image is smaller.
    dst_y = max(0, (height - new_height) // 2)
    dst_x = max(0, (width - new_width) // 2)

    copy_height = min(height, new_height)
    copy_width = min(width, new_width)

    canvas[
        :,
        :,
        dst_y:dst_y + copy_height,
        dst_x:dst_x + copy_width
    ] = resized[
        :,
        :,
        src_y:src_y + copy_height,
        src_x:src_x + copy_width
    ]

    return canvas


# --------------------------------------------------
# 6. Run the shift experiment
# --------------------------------------------------

def run_shift_experiment(image, orientation, bank):
    original_s1, original_c1 = calculate_features(image, bank)

    shifts = list(range(0, 11))

    s1_correlations = []
    c1_correlations = []

    for shift in shifts:
        transformed = shift_image(
            image,
            shift,
            orientation
        )

        transformed_s1, transformed_c1 = calculate_features(
            transformed,
            bank
        )

        s1_corr = compare_feature_sets(
            original_s1,
            transformed_s1
        )

        c1_corr = compare_feature_sets(
            original_c1,
            transformed_c1
        )

        s1_correlations.append(s1_corr)
        c1_correlations.append(c1_corr)

        print(
            f"{orientation} | Shift={shift:2d} | "
            f"S1={s1_corr:.4f} | C1={c1_corr:.4f}"
        )

    return shifts, s1_correlations, c1_correlations


# --------------------------------------------------
# 7. Run the scale experiment
# --------------------------------------------------

def run_scale_experiment(image, orientation, bank):
    original_s1, original_c1 = calculate_features(image, bank)

    factors = [
        0.7, 0.8, 0.9, 1.0,
        1.1, 1.2, 1.3, 1.4
    ]

    s1_correlations = []
    c1_correlations = []

    for factor in factors:
        transformed = scale_image(image, factor)

        transformed_s1, transformed_c1 = calculate_features(
            transformed,
            bank
        )

        s1_corr = compare_feature_sets(
            original_s1,
            transformed_s1
        )

        c1_corr = compare_feature_sets(
            original_c1,
            transformed_c1
        )

        s1_correlations.append(s1_corr)
        c1_correlations.append(c1_corr)

        print(
            f"{orientation} | Scale={factor:.1f} | "
            f"S1={s1_corr:.4f} | C1={c1_corr:.4f}"
        )

    return factors, s1_correlations, c1_correlations


# --------------------------------------------------
# 8. Save all numerical results
# --------------------------------------------------

def save_results_csv(all_results):
    output_path = RESULTS_DIR / "activity1_invariance.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "experiment",
            "orientation",
            "transformation_value",
            "S1_correlation",
            "C1_correlation"
        ])

        for experiment, orientation, values, s1_values, c1_values in all_results:
            for value, s1_corr, c1_corr in zip(
                values,
                s1_values,
                c1_values
            ):
                writer.writerow([
                    experiment,
                    orientation,
                    value,
                    s1_corr,
                    c1_corr
                ])

    print(f"\nCSV saved to: {output_path}")


# --------------------------------------------------
# 9. Plot shift and scale results
# --------------------------------------------------


def plot_results(all_results, experiment):
    orientations = ["horizontal", "vertical"]

    for orientation in orientations:
        matching_results = [
            result
            for result in all_results
            if result[0] == experiment
            and result[1] == orientation
        ]

        if not matching_results:
            print(
                f"No results found for {experiment} - {orientation}"
            )
            continue

        _, _, values, s1_values, c1_values = matching_results[0]

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.plot(
            values,
            s1_values,
            marker="o",
            linewidth=2,
            label="S1"
        )

        ax.plot(
            values,
            c1_values,
            marker="s",
            linestyle="--",
            linewidth=2,
            label="C1"
        )

        if experiment == "shift":
            ax.set_xlabel("Shift (pixels)")
            ax.set_title(
                f"Shift Invariance - {orientation.capitalize()} Bar"
            )
            filename = (
                f"activity1_shift_{orientation}_invariance.png"
            )

        elif experiment == "scale":
            ax.set_xlabel("Scale factor")
            ax.set_title(
                f"Scale Invariance - {orientation.capitalize()} Bar"
            )
            filename = (
                f"activity1_scale_{orientation}_invariance.png"
            )

        else:
            raise ValueError(f"Unknown experiment: {experiment}")

        ax.set_ylabel("Pearson Correlation")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        output_path = RESULTS_DIR / filename
        fig.savefig(output_path, dpi=200)
        plt.close(fig)

        print(f"Plot saved: {output_path}")


# --------------------------------------------------
# 10. Main
# --------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading synthetic images...")

    horizontal_image = load_synthetic_image("horizontal")
    vertical_image = load_synthetic_image("vertical")

    print("Building Gabor bank...")

    bank = build_gabor_bank()

    print(f"Number of Gabor scales used: {len(bank)}")
    print(f"Scale sizes configured: {GABOR_SCALES}")

    all_results = []

    for orientation, image in [
        ("horizontal", horizontal_image),
        ("vertical", vertical_image)
    ]:

        print("\n" + "=" * 60)
        print(f"SHIFT EXPERIMENT: {orientation}")
        print("=" * 60)

        values, s1_values, c1_values = run_shift_experiment(
            image,
            orientation,
            bank
        )

        all_results.append((
            "shift",
            orientation,
            values,
            s1_values,
            c1_values
        ))

        print("\n" + "=" * 60)
        print(f"SCALE EXPERIMENT: {orientation}")
        print("=" * 60)

        values, s1_values, c1_values = run_scale_experiment(
            image,
            orientation,
            bank
        )

        all_results.append((
            "scale",
            orientation,
            values,
            s1_values,
            c1_values
        ))

    save_results_csv(all_results)

    plot_results(all_results, "shift")
    plot_results(all_results, "scale")

    print("\nAll invariance experiments completed.")


if __name__ == "__main__":
    main()
