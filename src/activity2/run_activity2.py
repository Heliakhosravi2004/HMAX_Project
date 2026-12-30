
import json
import subprocess
import sys
import numpy as np

from src.config import PROJECT_ROOT, ACTIVITY2_RESULTS_DIR


def run_script(script_name, split_number):
    command = [
        sys.executable,
        "-m",
        f"src.activity2.{script_name}",
        str(split_number)
    ]

    print("\n" + "=" * 55)
    print(f"Running {script_name} for Split {split_number}")
    print("=" * 55)

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True
    )


def main():

    split_numbers = [1, 2, 3]

    # Run prototype extraction and classification
    for split_number in split_numbers:

        run_script(
            "extract_prototypes",
            split_number
        )

        run_script(
            "train_classifier",
            split_number
        )

    # Collect results from all splits
    accuracies = []

    for split_number in split_numbers:

        metrics_path = (
            ACTIVITY2_RESULTS_DIR
            / f"activity2_split{split_number}_N200_metrics.json"
        )

        with open(metrics_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        accuracy = metrics["accuracy"]
        accuracies.append(accuracy)

        print(
            f"Split {split_number} accuracy: "
            f"{accuracy:.4f}"
        )

    mean_accuracy = float(np.mean(accuracies))
    std_accuracy = float(np.std(accuracies, ddof=1))

    summary = {
        "N": 200,
        "beta": 0.001,
        "split_accuracies": accuracies,
        "mean_accuracy": mean_accuracy,
        "std_accuracy": std_accuracy
    }

    ACTIVITY2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = ACTIVITY2_RESULTS_DIR / "activity2_N200_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 55)
    print("ACTIVITY 2 - BASELINE RESULTS")
    print("=" * 55)
    print(f"Mean accuracy: {mean_accuracy:.4f}")
    print(f"Std accuracy:  {std_accuracy:.4f}")
    print(f"Mean ± Std: {mean_accuracy * 100:.2f}% ± {std_accuracy * 100:.2f}%")
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
