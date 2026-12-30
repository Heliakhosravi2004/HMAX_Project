
import numpy as np
import torch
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


def load_synthetic_image(image_name):
    """Load a synthetic grayscale image and convert it to a PyTorch tensor."""

    image_path = SYNTHETIC_DIR / f"{image_name}.npy"
    image_array = np.load(image_path)

    image_tensor = torch.from_numpy(image_array).float()
    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)

    return image_tensor


def build_gabor_bank():
    """Create the Gabor filter bank required for Activity 1."""

    full_bank = h.serre2007_gabor_bank()
    selected_bank = full_bank[:len(GABOR_SCALES)]

    return selected_bank


def analyze_gabor_bank(bank):
    """Check zero-mean and unit-L2-norm properties of Gabor filters."""

    print("\n========== GABOR BANK ANALYSIS ==========")

    for scale_index, filters in enumerate(bank):
        for orientation_index, kernel in enumerate(filters):

            mean_value = kernel.mean().item()
            l2_norm = torch.linalg.vector_norm(kernel).item()

            print(
                f"Scale {GABOR_SCALES[scale_index]:2d}, "
                f"Orientation {orientation_index + 1}: "
                f"mean={mean_value:.8f}, "
                f"L2 norm={l2_norm:.8f}"
            )


def visualize_gabor_bank(bank):
    orientations = [0, 45, 90, 135]

    fig, axes = plt.subplots(
        nrows=len(bank),
        ncols=len(orientations),
        figsize=(12, 18),
    )

    for scale_index, filters in enumerate(bank):

        for orientation_index, kernel in enumerate(filters):

            kernel_array = kernel.detach().cpu().numpy()

            # نمایش متقارن مقادیر مثبت و منفی فیلتر
            limit = max(abs(kernel_array.min()), abs(kernel_array.max()))

            axes[scale_index, orientation_index].imshow(
                kernel_array,
                cmap="gray",
                vmin=-limit,
                vmax=limit,
            )

            axes[scale_index, orientation_index].set_title(
                f"Size {GABOR_SCALES[scale_index]} - "
                f"{orientations[orientation_index]}°"
            )

            axes[scale_index, orientation_index].axis("off")

    fig.suptitle("Gabor Filter Bank: 8 Scales and 4 Orientations", fontsize=14)

    fig.tight_layout()

    output_path = RESULTS_DIR / "activity1_gabor_filter_bank.png"

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nGabor filter bank visualization saved: {output_path}")

def run_s1(image, bank):
    """Compute S1 responses using the library implementation."""

    return h.s1_response(
        image,
        bank,
        padding="same",
        normalize=False,
    )


def run_c1(s1_outputs):
    """Compute C1 responses using our own implementation."""

    return pool_1c(
        s1_outputs,
        grids=C1_GRIDS,
        strides=C1_STRIDES,
    )


def save_feature_visualization(image, s1_outputs, c1_outputs, image_name):
    """Save a visualization of the input, S1 and C1 feature maps."""

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))

    # Original image
    axes[0, 0].imshow(image[0, 0].numpy(), cmap="gray")
    axes[0, 0].set_title("Input image")
    axes[0, 0].axis("off")

    # S1: first scale, four orientations
    for orientation in range(4):
        axes[0, orientation].imshow(
            s1_outputs[0][0, orientation].numpy(),
            cmap="gray",
        )
        axes[0, orientation].set_title(
            f"S1 - Orientation {orientation + 1}"
        )
        axes[0, orientation].axis("off")

    # C1: four bands, maximum over orientations for visualization
    for band_index in range(4):
        c1_map = c1_outputs[band_index][0].amax(dim=0)

        axes[1, band_index].imshow(
            c1_map.numpy(),
            cmap="gray",
        )
        axes[1, band_index].set_title(f"C1 - Band {band_index + 1}")
        axes[1, band_index].axis("off")

    # Show the original image again for comparison
    axes[2, 0].imshow(image[0, 0].numpy(), cmap="gray")
    axes[2, 0].set_title("Original")
    axes[2, 0].axis("off")

    # Display the remaining C1 bands
    for band_index in range(1, 4):
        c1_map = c1_outputs[band_index][0].amax(dim=0)

        axes[2, band_index].imshow(
            c1_map.numpy(),
            cmap="gray",
        )
        axes[2, band_index].set_title(
            f"C1 - Band {band_index + 1}"
        )
        axes[2, band_index].axis("off")

    plt.tight_layout()

    output_path = RESULTS_DIR / f"{image_name}_features.png"
    plt.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"Feature visualization saved: {output_path}")


def main():

    print("========================================")
    print("          HMAX - ACTIVITY 1")
    print("========================================")

    # 1. Build Gabor bank
    bank = build_gabor_bank()
    visualize_gabor_bank(bank)

    print(f"\nNumber of selected scales: {len(bank)}")
    print(f"Number of orientations: {bank[0].shape[0]}")

    # 2. Analyze Gabor filters
    analyze_gabor_bank(bank)

    # 3. Process synthetic images
    image_names = ["horizontal", "vertical", "diagonal"]

    for image_name in image_names:

        print(f"\n========== IMAGE: {image_name} ==========")

        image = load_synthetic_image(image_name)

        # S1
        s1_outputs = run_s1(image, bank)

        print("S1 shapes:")
        for index, output in enumerate(s1_outputs):
            print(f"Scale {index + 1}: {tuple(output.shape)}")

        # C1
        c1_outputs = run_c1(s1_outputs)

        print("C1 shapes:")
        for index, output in enumerate(c1_outputs):
            print(f"Band {index + 1}: {tuple(output.shape)}")

        # Save feature maps
        save_feature_visualization(
            image,
            s1_outputs,
            c1_outputs,
            image_name,
        )

    print("\nActivity 1 initial pipeline completed.")


if __name__ == "__main__":
    main()
