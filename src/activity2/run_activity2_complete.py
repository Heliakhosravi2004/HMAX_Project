
import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "caltech101"
RESULTS_DIR = PROJECT_ROOT / "results" / "activity2"

SPLITS = [1, 2, 3]
N_VALUES = [12, 52, 200, 1000]
PATCH_SIZES = [4, 8, 12, 16]


def output_exists(path):
    return path.exists() and path.stat().st_size > 0


def run_module(module_name, *args):
    command = [
        sys.executable,
        "-m",
        module_name,
        *[str(arg) for arg in args],
    ]

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        print(f"\n[ERROR] {module_name}")
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        raise subprocess.CalledProcessError(
            result.returncode,
            command,
        )


def run_if_needed(description, output_paths, module_name, *args, force=False):
    if not force and all(output_exists(path) for path in output_paths):
        print(f"\n[SKIP] {description}")
        print("Existing outputs found.")
        return

    print(f"\n[RUN] {description}")
    run_module(module_name, *args)


def ensure_prototypes(
    description,
    prototype_dir,
    module_name,
    split_number,
    force=False,
):
    prototype_paths = [
        prototype_dir / f"prototypes_{size}.pt"
        for size in PATCH_SIZES
    ]

    if not force and all(output_exists(path) for path in prototype_paths):
        print(f"\n[SKIP] {description}")
        return

    print(f"\n[RUN] {description}")
    run_module(module_name, split_number)


def run_beta_cross_validation(force=False):
    print("\n\n### BETA CROSS-VALIDATION ###")

    folds_path = DATA_DIR / "folds_split_1.json"

    beta_result = RESULTS_DIR / "beta_cv_results.csv"

    cv_prototype_paths = [
        DATA_DIR
        / "cv_prototypes"
        / f"fold_{fold}"
        / "prototypes_N200.pt"
        for fold in range(1, 6)
    ]

    if not force and output_exists(beta_result):
        print("\n[SKIP] Beta cross-validation results already exist.")
        return

    if force or not output_exists(folds_path):
        run_module("src.activity2.create_cv_folds")

    if force or not all(output_exists(p) for p in cv_prototype_paths):
        run_module("src.activity2.extract_cv_prototypes")

    run_module("src.activity2.tune_beta_cv")


def run_standard_prototypes(force=False):
    print("\n\n### STANDARD PROTOTYPES ###")

    for split in SPLITS:
        prototype_dir = (
            DATA_DIR / "prototypes"
            if split == 1
            else DATA_DIR / f"prototypes_split{split}"
        )

        ensure_prototypes(
            f"Standard prototypes for Split {split}",
            prototype_dir,
            "src.activity2.extract_prototypes",
            split,
            force,
        )


def run_hmax_n_comparison(force=False):
    print("\n\n### HMAX PROTOTYPE COUNT COMPARISON ###")

    for split in SPLITS:
        for n in N_VALUES:
            metrics_path = (
                RESULTS_DIR
                / f"activity2_split{split}_N{n}_metrics.json"
            )

            run_if_needed(
                f"HMAX N={n}, Split {split}",
                [metrics_path],
                "src.activity2.train_classifier",
                split,
                n,
                force=force,
            )


def run_raw_pixels(force=False):
    print("\n\n### RAW PIXELS BASELINE ###")

    for split in SPLITS:
        metrics_path = (
            RESULTS_DIR
            / f"activity2_raw_pixels_split{split}_metrics.json"
        )

        run_if_needed(
            f"Raw Pixels, Split {split}",
            [metrics_path],
            "src.activity2.evaluate_raw_pixels",
            split,
            force=force,
        )


def run_c1_baseline(force=False):
    print("\n\n### C1 BASELINE ###")

    for split in SPLITS:
        metrics_path = (
            RESULTS_DIR
            / f"activity2_c1_baseline_split{split}_metrics.json"
        )

        run_if_needed(
            f"C1 baseline, Split {split}",
            [metrics_path],
            "src.activity2.evaluate_c1_baseline",
            split,
            force=force,
        )


def run_noisy_prototypes(force=False):
    print("\n\n### NOISY PROTOTYPES ###")

    for split in SPLITS:
        prototype_dir = (
            DATA_DIR / f"prototypes_noisy_split{split}"
        )

        ensure_prototypes(
            f"Noisy prototypes, Split {split}",
            prototype_dir,
            "src.activity2.extract_noisy_prototypes",
            split,
            force,
        )

        metrics_path = (
            RESULTS_DIR
            / f"activity2_noisy_split{split}_N200_metrics.json"
        )

        run_if_needed(
            f"Noisy prototype evaluation, Split {split}",
            [metrics_path],
            "src.activity2.evaluate_noisy_prototypes",
            split,
            200,
            force=force,
        )


def run_single_class_prototypes(force=False):
    print("\n\n### SINGLE-CLASS PROTOTYPES ###")

    for split in SPLITS:
        prototype_dir = (
            DATA_DIR
            / f"prototypes_single_Faces_split{split}"
        )

        ensure_prototypes(
            f"Single-Faces prototypes, Split {split}",
            prototype_dir,
            "src.activity2.extract_single_class_prototypes",
            split,
            force,
        )

        metrics_path = (
            RESULTS_DIR
            / f"activity2_single_Faces_split{split}_N200_metrics.json"
        )

        run_if_needed(
            f"Single-Faces evaluation, Split {split}",
            [metrics_path],
            "src.activity2.evaluate_single_class_prototypes",
            split,
            200,
            force=force,
        )


def run_shift_experiment(force=False):
    print("\n\n### SHIFT EXPERIMENT ###")

    for split in SPLITS:
        result_path = (
            RESULTS_DIR / f"activity2_shift_all_split{split}.json"
        )

        run_if_needed(
            f"Shift experiment, Split {split}",
            [result_path],
            "src.activity2.evaluate_shift_all",
            split,
            force=force,
        )


def run_scale_experiment(force=False):
    print("\n\n### SCALE EXPERIMENT ###")

    for split in SPLITS:
        result_path = (
            RESULTS_DIR / f"activity2_scale_all_split{split}.json"
        )

        run_if_needed(
            f"Scale experiment, Split {split}",
            [result_path],
            "src.activity2.evaluate_scale_all",
            split,
            force=force,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run all Activity 2 experiments."
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun all steps, even if outputs already exist.",
    )

    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("ACTIVITY 2 - COMPLETE PIPELINE")
    print("=" * 70)
    print("Project:", PROJECT_ROOT)
    print("Force mode:", args.force)

    run_beta_cross_validation(args.force)
    run_standard_prototypes(args.force)
    run_hmax_n_comparison(args.force)
    run_raw_pixels(args.force)
    run_c1_baseline(args.force)
    run_noisy_prototypes(args.force)
    run_single_class_prototypes(args.force)
    run_shift_experiment(args.force)
    run_scale_experiment(args.force)

    summary_script = (
        PROJECT_ROOT / "src" / "activity2" / "summarize_activity2.py"
    )
    if not summary_script.exists():
        raise FileNotFoundError(
            f"Summary script not found: {summary_script}"
        )
    
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.activity2.summarize_activity2",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
