
import subprocess
import sys
import shutil
from pathlib import Path
import contextlib
import io


# مسیر اصلی پروژه
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# پوشه ذخیره خروجی‌های فعالیت اول
RESULTS_DIR = PROJECT_ROOT / "results"
ACTIVITY1_RESULTS_DIR = RESULTS_DIR / "activity1"
ACTIVITY1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# مراحل اجرای فعالیت اول به ترتیب
EXPERIMENTS = [
    (
        "Create synthetic images",
        "src.activity1.create_synthetic_images",
        [],
    ),
    (
        "Manual Gabor filter comparison",
        "src.activity1.gabor_manual",
        [],
    ),
    (
        "Orientation channel verification",
        "tests.test_orientation_channels",
        [],
    ),
    (
        "Main HMAX pipeline",
        "src.activity1.activity1",
        [
            "horizontal_features.png",
            "vertical_features.png",
            "diagonal_features.png",
            "activity1_gabor_filter_bank.png",
        ],
    ),
    (
        "S1 experiments",
        "tests.test_s1_methods",
        [
            "s1_orientation_responses.png",
        ],
    ),
    (
        "C1 and dilation experiments",
        "tests.test_c1_dilation",
        [
            "activity1_s1_all_scales.png",
            "activity1_c1_all_bands.png",
        ],
    ),
    (
        "Shift and scale invariance",
        "tests.test_invariance",
        [
            "activity1_invariance.csv",
            "activity1_shift_horizontal_invariance.png",
            "activity1_shift_vertical_invariance.png",
            "activity1_scale_horizontal_invariance.png",
            "activity1_scale_vertical_invariance.png",
        ],
    ),
]



def run_experiment(title, module_name):
    print("\n" + "=" * 65)
    print(f"RUNNING: {title}")
    print("=" * 65)

    result = subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=PROJECT_ROOT,
    )

    if result.returncode != 0:
        print(f"\nERROR: {title} failed.", file=sys.stderr)

        raise subprocess.CalledProcessError(
            result.returncode,
            result.args,
        )

    print(f"\nCompleted successfully: {title}")


def collect_outputs(file_names):
    if not file_names:
        print("No additional output files to collect.")
        return

    print("\nCollecting output files:")

    for file_name in file_names:
        source = RESULTS_DIR / file_name

        if source.exists():
            destination = ACTIVITY1_RESULTS_DIR / file_name
            shutil.copy2(source, destination)

            print(f"[SAVED] {destination}")

        else:
            print(f"[WARNING] Output not found: {source}")



def main():
    completed = []

    print("\n" + "=" * 65)
    print("              HMAX - ACTIVITY 1")
    print("=" * 65)

    print(f"Project directory: {PROJECT_ROOT}")
    print(f"Results directory: {ACTIVITY1_RESULTS_DIR}")

    for title, module_name, output_files in EXPERIMENTS:

        run_experiment(title, module_name)

        collect_outputs(output_files)

        completed.append(title)

    print("\n" + "=" * 65)
    print("ACTIVITY 1 EXECUTION COMPLETED")
    print("=" * 65)

    print("\nCompleted experiments:")

    for index, title in enumerate(completed, start=1):
        print(f"{index}. {title}")

    print("\nAll collected output files are saved in:")
    print(ACTIVITY1_RESULTS_DIR)

    print("\nGenerating final report...")

    from src.activity1.summarize_activity1 import main as print_summary

    print_summary()


if __name__ == "__main__":
    main()
