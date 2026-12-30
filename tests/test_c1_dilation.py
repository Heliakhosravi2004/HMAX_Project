import numpy as np
import torch
import matplotlib.pyplot as plt

from numpy.lib.stride_tricks import sliding_window_view

import neurosush.hmax as h

from src.config import (
    SYNTHETIC_DIR,
    RESULTS_DIR,
    GABOR_SCALES,
    C1_GRIDS,
    C1_STRIDES,
)

from src.student_hmax import pool_1c


def load_image(image_name):
    """بارگذاری تصویر و تبدیل آن به Tensor."""
    image_array = np.load(SYNTHETIC_DIR / f"{image_name}.npy")

    image = torch.from_numpy(image_array).float()
    return image.unsqueeze(0).unsqueeze(0)


def build_gabor_bank():
    """ساخت بانک هشت مقیاس Gabor."""
    full_bank = h.serre2007_gabor_bank()
    return full_bank[:len(GABOR_SCALES)]


def grayscale_dilation_sampled(feature_map, grid, stride):
    """
    محاسبه اتساع خاکستری با پنجره مربعی
    و نمونه‌برداری با گام مشخص.

    feature_map دارای شکل (T, H, W) است.
    """
    array = feature_map.detach().cpu().numpy()

    # ایجاد تمام پنجره‌های ممکن با اندازه grid × grid
    windows = sliding_window_view(
        array,
        window_shape=(grid, grid),
        axis=(-2, -1)
    )

    # انتخاب بیشترین مقدار هر پنجره
    dilated = windows.max(axis=(-2, -1))

    # نمونه‌برداری با گام stride
    sampled = dilated[..., ::stride, ::stride]

    return torch.from_numpy(sampled.copy()).to(feature_map.dtype)


def visualize_s1(image_name, s1_outputs):
    """نمایش پاسخ چهار جهت در هشت مقیاس S1."""
    fig, axes = plt.subplots(
        8, 4,
        figsize=(13, 20)
    )

    for scale_index, scale_output in enumerate(s1_outputs):
        for orientation in range(4):

            response = scale_output[0, orientation].numpy()

            axes[scale_index, orientation].imshow(
                response,
                cmap="gray"
            )

            axes[scale_index, orientation].set_title(
                f"Scale {GABOR_SCALES[scale_index]}, "
                f"Orientation {orientation + 1}"
            )

            axes[scale_index, orientation].axis("off")

    plt.suptitle(
        f"S1 Responses - {image_name.capitalize()} Image",
        fontsize=16
    )
    plt.tight_layout()

    path = RESULTS_DIR / f"activity1_{image_name}_s1_all_scales.png"
    plt.savefig(path, dpi=180)
    plt.close(fig)

    print(f"S1 visualization saved: {path}")


def visualize_c1(image_name, c1_outputs):
    """نمایش چهار جهت در چهار Band خروجی C1."""
    fig, axes = plt.subplots(
        4, 4,
        figsize=(12, 12)
    )

    for band_index, band_output in enumerate(c1_outputs):
        for orientation in range(4):

            response = band_output[0, orientation].numpy()

            axes[band_index, orientation].imshow(
                response,
                cmap="gray"
            )

            axes[band_index, orientation].set_title(
                f"Band {band_index + 1}, "
                f"Orientation {orientation + 1}"
            )

            axes[band_index, orientation].axis("off")

    plt.suptitle(
        f"C1 Responses - {image_name.capitalize()} Image",
        fontsize=16
    )
    plt.tight_layout()

    path = RESULTS_DIR / f"activity1_{image_name}_c1_all_bands.png"
    plt.savefig(path, dpi=180)
    plt.close(fig)

    print(f"C1 visualization saved: {path}")


def verify_dilation_equivalence(s1_outputs, c1_outputs):
    """
    بررسی برابری خروجی pool_1c خودمان
    با اتساع خاکستری و نمونه‌برداری.
    """
    print("\n========== DILATION EQUIVALENCE TEST ==========")

    all_bands_equal = True

    for band_index in range(4):

        scale_a = s1_outputs[2 * band_index][0]
        scale_b = s1_outputs[2 * band_index + 1][0]

        # مرحله اول: Max روی دو مقیاس متوالی
        combined = torch.maximum(scale_a, scale_b)

        grid = C1_GRIDS[band_index]
        stride = C1_STRIDES[band_index]

        # روش اول: تابع اختصاصی دانشجو
        student_result = c1_outputs[band_index][0]

        # روش دوم: اتساع خاکستری و نمونه‌برداری
        dilation_result = grayscale_dilation_sampled(
            combined,
            grid,
            stride
        )

        difference = torch.abs(
            student_result - dilation_result
        )

        max_difference = difference.max().item()
        mean_difference = difference.mean().item()

        is_equal = torch.allclose(
            student_result,
            dilation_result,
            atol=1e-6,
            rtol=1e-6
        )

        all_bands_equal = all_bands_equal and is_equal

        print(f"\nBand {band_index + 1}")
        print(f"Grid: {grid} × {grid}")
        print(f"Stride: {stride}")
        print(f"Student output shape: {tuple(student_result.shape)}")
        print(f"Dilation output shape: {tuple(dilation_result.shape)}")
        print(f"Maximum difference: {max_difference:.10e}")
        print(f"Mean difference: {mean_difference:.10e}")
        print(f"Equivalent: {is_equal}")

    print("\nOverall result:", all_bands_equal)

    return all_bands_equal


def main():
    print("========================================")
    print("       HMAX - C1 EXPERIMENTS")
    print("========================================")

    bank = build_gabor_bank()

    image_names = [
        "horizontal",
        "vertical",
        "diagonal",
    ]

    for image_name in image_names:

        print(f"\n========== {image_name.upper()} IMAGE ==========")

        image = load_image(image_name)

        # محاسبه پاسخ S1
        s1_outputs = h.s1_response(
            image,
            bank,
            padding="same",
            normalize=False
        )

        print("\nS1 output shapes:")

        for index, output in enumerate(s1_outputs):
            print(
                f"Scale {GABOR_SCALES[index]}: "
                f"{tuple(output.shape)}"
            )

        # محاسبه C1 با تابع اختصاصی خودمان
        c1_outputs = pool_1c(
            s1_outputs,
            grids=C1_GRIDS,
            strides=C1_STRIDES
        )

        print("\nC1 output shapes:")

        for index, output in enumerate(c1_outputs):
            print(
                f"Band {index + 1}: "
                f"{tuple(output.shape)}"
            )

        # ذخیره نقشه‌های S1 و C1
        visualize_s1(image_name, s1_outputs)
        visualize_c1(image_name, c1_outputs)

        # بررسی معادل بودن با اتساع خاکستری
        verify_dilation_equivalence(
            s1_outputs,
            c1_outputs
        )

    print("\nC1 experiments completed.")


if __name__ == "__main__":
    main()

