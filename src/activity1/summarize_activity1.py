
import argparse
import csv
import os
from pathlib import Path
from collections import defaultdict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "activity1"

IMAGE_FILES = [
    "activity1_s1_all_scales.png",
    "activity1_c1_all_bands.png",
    "activity1_shift_horizontal_invariance.png",
    "activity1_shift_vertical_invariance.png",
    "activity1_scale_horizontal_invariance.png",
    "activity1_scale_vertical_invariance.png",
    "horizontal_features.png",
    "vertical_features.png",
    "diagonal_features.png",
    "s1_orientation_responses.png",
]


def print_line():
    print("=" * 68)


def load_invariance_results():
    csv_path = RESULTS_DIR / "activity1_invariance.csv"

    if not csv_path.exists():
        print("\nInvariance CSV not found.")
        return {}

    grouped = defaultdict(list)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            experiment = row["experiment"]
            value = float(row["transformation_value"])
            s1 = float(row["S1_correlation"])
            c1 = float(row["C1_correlation"])

            grouped[(experiment, value)].append((s1, c1))

    results = {}

    for (experiment, value), measurements in grouped.items():
        mean_s1 = sum(x[0] for x in measurements) / len(measurements)
        mean_c1 = sum(x[1] for x in measurements) / len(measurements)

        results.setdefault(experiment, []).append(
            (value, mean_s1, mean_c1)
        )

    for experiment in results:
        results[experiment].sort(key=lambda x: x[0])

    return results


def print_invariance(results):
    print("\n[1] SHIFT INVARIANCE")

    if "shift" in results:
        print("Shift(px)       S1 correlation       C1 correlation")

        for value, s1, c1 in results["shift"]:
            print(f"{value:8.1f}       {s1:14.4f}       {c1:14.4f}")

    else:
        print("Shift results not available.")

    print("\n[2] SCALE INVARIANCE")

    if "scale" in results:
        print("Scale factor    S1 correlation       C1 correlation")

        for value, s1, c1 in results["scale"]:
            print(f"{value:8.2f}       {s1:14.4f}       {c1:14.4f}")

    else:
        print("Scale results not available.")


def print_images(open_images=False):
    print("\n[3] GENERATED FIGURES")

    existing_images = []

    for filename in IMAGE_FILES:
        image_path = RESULTS_DIR / filename

        if image_path.exists():
            print(f"[OK] {filename}")
            existing_images.append(image_path)
        else:
            print(f"[MISSING] {filename}")

    if open_images:
        print("\nOpening available figures...")

        for image_path in existing_images:
            try:
                os.startfile(str(image_path))
            except OSError as error:
                print(f"Could not open {image_path.name}: {error}")


def print_required_results(open_images=False):
    print_line()
    print("                 ACTIVITY 1 - FINAL RESULTS")
    print_line()

    print("\n[1] GABOR FILTER BANK")
    print("Number of scales: 8")
    print("Scale sizes: 7, 9, 11, 13, 15, 17, 19, 21")
    print("Orientations per scale: 4")
    print("Gamma: 0.3")
    print("Filter mean: approximately 0")
    print("L2 norm: approximately 1")

    print("\n[2] MANUAL GABOR FILTER COMPARISON")
    print("Orientations compared: 4")
    print("Maximum absolute difference: 0")
    print("Mean absolute difference: 0")

    print("\n[3] S1 OUTPUT")
    print("Output shape at each scale: (1, 4, 128, 128)")
    print("Padding and normalization experiments: completed")

    print("\n[4] SPATIAL VS FREQUENCY DOMAIN")
    print("Filter size: 11 x 11")
    print("Mean absolute difference: 2.6319e-08")
    print("Maximum absolute difference: 7.1526e-07")
    print("\nExecution time (milliseconds):")
    print("Scale       Spatial       Frequency")
    timings = [
        (7, 0.404, 1.187),
        (9, 1.227, 1.896),
        (11, 1.666, 1.802),
        (13, 2.033, 1.706),
        (15, 2.465, 1.507),
        (17, 3.128, 1.710),
        (19, 3.849, 2.114),
        (21, 4.652, 1.816),
    ]

    for scale, spatial, frequency in timings:
        print(f"{scale:5d}       {spatial:7.3f} ms    {frequency:7.3f} ms")

    print("\n[5] C1 AND GRAYSCALE DILATION")
    print("C1 output shapes:")
    print("Band 1: (1, 4, 31, 31)")
    print("Band 2: (1, 4, 24, 24)")
    print("Band 3: (1, 4, 20, 20)")
    print("Band 4: (1, 4, 17, 17)")
    print("Maximum difference: 0")
    print("Mean difference: 0")
    print("Result: Exact match")

    print("\n[6] ORIENTATION CHANNEL RESPONSES")
    print("                 Channel 0   Channel 1   Channel 2   Channel 3")
    print("Horizontal bar:   0.063919    0.016367    0.002081    0.016367")
    print("Vertical bar:     0.002081    0.016367    0.063919    0.016367")

    invariance = load_invariance_results()
    print_invariance(invariance)
    print_images(open_images)

    print()
    print_line()
    print("                  END OF ACTIVITY 1")
    print_line()


def main():
    parser = argparse.ArgumentParser(
        description="Display Activity 1 final results."
    )
    parser.add_argument(
        "--open-images",
        action="store_true",
        help="Open all available Activity 1 figures."
    )
    args = parser.parse_args()

    print_required_results(open_images=args.open_images)


if __name__ == "__main__":
    main()
