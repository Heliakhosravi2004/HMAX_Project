import time

import torch
import matplotlib.pyplot as plt
import neurosush.hmax as h
import csv
from pathlib import Path

from src.config import (
    SYNTHETIC_DIR,
    RESULTS_DIR,
    GABOR_SCALES,
)


def load_image(image_name):
    """بارگذاری تصویر و تبدیل آن به Tensor مناسب برای HMAX."""
    image_array = __import__("numpy").load(
        SYNTHETIC_DIR / f"{image_name}.npy"
    )

    image = torch.from_numpy(image_array).float()
    image = image.unsqueeze(0).unsqueeze(0)

    return image


def build_gabor_bank():
    """ساخت بانک شامل هشت اندازه فیلتر و چهار جهت."""
    full_bank = h.serre2007_gabor_bank()
    return full_bank[:len(GABOR_SCALES)]


def run_s1(image, bank, padding, normalize):
    """محاسبه پاسخ S1 با تنظیمات مشخص."""
    return h.s1_response(
        image,
        bank,
        padding=padding,
        normalize=normalize
    )


def print_output_information(outputs, title):
    """چاپ ابعاد و دامنه پاسخ‌های S1."""
    print(f"\n{title}")
    print("-" * 55)

    for index, output in enumerate(outputs):
        print(
            f"Scale {GABOR_SCALES[index]:2d}: "
            f"shape={tuple(output.shape)}, "
            f"min={output.min().item():.5f}, "
            f"max={output.max().item():.5f}, "
            f"mean={output.mean().item():.5f}"
        )

def save_s1_metrics(
    image_name,
    base_outputs,
    normalized_outputs,
    same_outputs,
    valid_outputs,
    spatial_times,
    frequency_times
):
    """ذخیره نتایج عددی آزمایش S1 در فایل CSV."""

    output_dir = RESULTS_DIR / "activity1"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"s1_{image_name}_metrics.csv"

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Filter_Size",
            "Raw_Min",
            "Raw_Max",
            "Raw_Mean",
            "Normalized_Max",
            "Same_Height",
            "Same_Width",
            "Valid_Height",
            "Valid_Width",
            "Spatial_Time_ms",
            "Frequency_Time_ms"
        ])

        for i in range(len(base_outputs)):
            raw = base_outputs[i]
            normalized = normalized_outputs[i]
            same = same_outputs[i]
            valid = valid_outputs[i]

            writer.writerow([
                GABOR_SCALES[i],
                raw.min().item(),
                raw.max().item(),
                raw.mean().item(),
                normalized.max().item(),
                same.shape[-2],
                same.shape[-1],
                valid.shape[-2],
                valid.shape[-1],
                spatial_times[i],
                frequency_times[i]
            ])

    print(f"Numeric results saved: {output_path}")

def compare_padding(image, bank, image_name):
    """مقایسه padding از نوع same و valid."""
    print(f"\n========== PADDING COMPARISON: {image_name} ==========")

    same_outputs = run_s1(
        image, bank,
        padding="same",
        normalize=False
    )

    valid_outputs = run_s1(
        image, bank,
        padding="valid",
        normalize=False
    )

    print_output_information(same_outputs, "Padding = same")
    print_output_information(valid_outputs, "Padding = valid")
    return same_outputs, valid_outputs

def compare_normalization(image, bank, image_name):
    """مقایسه پاسخ خام با پاسخ نرمال‌شده."""
    print(f"\n========== NORMALIZATION COMPARISON: {image_name} ==========")

    raw_outputs = run_s1(
        image, bank,
        padding="same",
        normalize=False
    )

    normalized_outputs = run_s1(
        image, bank,
        padding="same",
        normalize=True
    )

    print("Scale | Raw max | Normalized max")
    print("-" * 45)

    for index in range(len(raw_outputs)):
        raw_max = raw_outputs[index].max().item()
        norm_max = normalized_outputs[index].max().item()

        print(
            f"{GABOR_SCALES[index]:5d} | "
            f"{raw_max:8.5f} | "
            f"{norm_max:14.5f}"
        )

    return raw_outputs, normalized_outputs


def save_s1_visualization(image, outputs, image_name):
    """ذخیره پاسخ چهار جهت فیلتر 11×11."""
    scale_index = GABOR_SCALES.index(11)
    response = outputs[scale_index][0]

    fig, axes = plt.subplots(1, 5, figsize=(16, 4))

    axes[0].imshow(image[0, 0].numpy(), cmap="gray")
    axes[0].set_title(f"Input: {image_name}")
    axes[0].axis("off")

    for orientation in range(4):
        axes[orientation + 1].imshow(
            response[orientation].numpy(),
            cmap="gray"
        )
        axes[orientation + 1].set_title(
            f"Orientation {orientation + 1}"
        )
        axes[orientation + 1].axis("off")

    plt.tight_layout()

    output_dir = RESULTS_DIR / "activity1"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"s1_{image_name}_orientation_responses.png"
    plt.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"\nVisualization saved: {output_path}")


def s1_frequency_response(image, filters):
    """
    محاسبه پاسخ S1 با روش حوزه فرکانس (FFT).
    این تابع معادل هم‌بستگی متقابل با padding از نوع same است.
    """
    import torch.nn.functional as F

    height, width = image.shape[-2:]
    num_filters = filters.shape[0]
    kernel_size = filters.shape[-1]

    padding = kernel_size // 2

    # افزودن صفر به اطراف تصویر؛ مشابه padding=same
    padded_image = F.pad(
        image[0, 0],
        (padding, padding, padding, padding)
    )

    padded_height, padded_width = padded_image.shape

    # اندازه FFT را طوری انتخاب می‌کنیم که هم‌بستگی دوری ایجاد نشود.
    fft_height = padded_height + kernel_size - 1
    fft_width = padded_width + kernel_size - 1

    image_fft = torch.fft.rfft2(
        padded_image,
        s=(fft_height, fft_width)
    )

    responses = []

    for filter_index in range(num_filters):
        kernel = filters[filter_index, 0]

        kernel_fft = torch.fft.rfft2(
            kernel,
            s=(fft_height, fft_width)
        )

        # ضرب طیف تصویر در مزدوج مختلط طیف فیلتر
        correlation_fft = image_fft * torch.conj(kernel_fft)

        correlation = torch.fft.irfft2(
            correlation_fft,
            s=(fft_height, fft_width)
        )

        # استخراج محدوده متناظر با خروجی same
        response = correlation[:height, :width].abs()
        responses.append(response)

    return torch.stack(responses, dim=0).unsqueeze(0)


def compare_spatial_and_frequency(image, bank):
    """مقایسه پاسخ مکانی و فرکانسی برای فیلتر 11 و زمان اجرای دو روش."""

    print("\n========== SPATIAL vs FREQUENCY ==========")
    spatial_times = []
    frequency_times = []

    # فیلتر اندازه 11 را انتخاب می‌کنیم.
    scale_index = GABOR_SCALES.index(11)
    filters_11 = bank[scale_index]

    spatial_output = h.s1_response(
        image,
        [filters_11],
        padding="same",
        normalize=False
    )[0]

    frequency_output = s1_frequency_response(
        image,
        filters_11
    )

    difference = torch.abs(spatial_output - frequency_output)

    print("\nComparison for filter size 11:")
    print(f"Spatial shape:   {tuple(spatial_output.shape)}")
    print(f"Frequency shape: {tuple(frequency_output.shape)}")
    print(f"Mean absolute difference: {difference.mean().item():.10e}")
    print(f"Maximum absolute difference: {difference.max().item():.10e}")

    # مقایسه زمان اجرا برای هر هشت اندازه
    print("\n========== EXECUTION TIME COMPARISON ==========")
    print("Times are averages in milliseconds.")
    print("Scale | Spatial (ms) | Frequency (ms)")
    print("-" * 48)

    repetitions = 30

    for scale_index, filters in enumerate(bank):
        # اجرای اولیه برای آماده شدن کتابخانه‌ها
        h.s1_response(
            image, [filters],
            padding="same",
            normalize=False
        )
        s1_frequency_response(image, filters)

        # زمان روش مکانی
        start = time.perf_counter()

        for _ in range(repetitions):
            h.s1_response(
                image, [filters],
                padding="same",
                normalize=False
            )

        spatial_time = (
            time.perf_counter() - start
        ) / repetitions * 1000
        spatial_times.append(spatial_time)

        # زمان روش فرکانسی
        start = time.perf_counter()

        for _ in range(repetitions):
            s1_frequency_response(image, filters)

        frequency_time = (
            time.perf_counter() - start
        ) / repetitions * 1000
        frequency_times.append(frequency_time)

        print(
            f"{GABOR_SCALES[scale_index]:5d} | "
            f"{spatial_time:12.3f} | "
            f"{frequency_time:13.3f}"
        )
    return spatial_times, frequency_times


def main():
    print("========================================")
    print("       HMAX - S1 EXPERIMENTS")
    print("========================================")

    bank = build_gabor_bank()

    print(f"Number of scales: {len(bank)}")
    print(f"Number of orientations: {bank[0].shape[0]}")

    # نام سه تصویر مصنوعی
    image_names = [
        "horizontal",
        "vertical",
        "diagonal"
    ]

    # اجرای تمام آزمایش‌های S1 برای هر تصویر
    for image_name in image_names:

        print("\n")
        print("=" * 65)
        print(f"PROCESSING IMAGE: {image_name.upper()}")
        print("=" * 65)

        # بارگذاری تصویر
        image = load_image(image_name)

        print(f"Input image shape: {tuple(image.shape)}")

        # آزمایش اول: پاسخ پایه S1
        base_outputs = run_s1(
            image,
            bank,
            padding="same",
            normalize=False
        )

        print_output_information(
            base_outputs,
            f"S1 BASELINE: {image_name}"
        )

        # آزمایش دوم: اثر padding
        same_outputs, valid_outputs = compare_padding(
            image, bank, image_name
        )

        # آزمایش سوم: اثر normalization
        raw_outputs, normalized_outputs = compare_normalization(
            image,
            bank,
            image_name
        )

        # ذخیره نقشه پاسخ چهار جهت
        save_s1_visualization(
            image,
            raw_outputs,
            image_name
        )

        # مقایسه روش مکانی و فرکانسی
        spatial_times, frequency_times = compare_spatial_and_frequency(
            image, bank, image_name
        )
        save_s1_metrics(
            image_name,
            base_outputs,
            normalized_outputs,
            same_outputs,
            valid_outputs,
            spatial_times,
            frequency_times
        )

        print(f"\nS1 experiments completed for {image_name}.")

    print("\n")
    print("=" * 65)
    print("ALL THREE S1 EXPERIMENTS COMPLETED SUCCESSFULLY.")
    print("=" * 65)


if __name__ == "__main__":
    main()