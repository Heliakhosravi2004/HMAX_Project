
import json
import subprocess
import sys
import numpy as np

from src.config import PROJECT_ROOT, ACTIVITY2_RESULTS_DIR

SPLITS = [1, 2, 3]
N_VALUES = [12, 52, 200, 1000]


def main():

    all_results = {}

    for n in N_VALUES:

        accuracies = []

        for split in SPLITS:

            print("\n" + "=" * 55)
            print(f"Split {split} | N = {n}")
            print("=" * 55)

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.activity2.train_classifier",
                    str(split),
                    str(n)
                ],
                cwd=PROJECT_ROOT,
                check=True
            )

            metrics_path = (
                ACTIVITY2_RESULTS_DIR
                / f"activity2_split{split}_N{n}_metrics.json"
            )

            with open(metrics_path, "r", encoding="utf-8") as file:
                metrics = json.load(file)

            accuracies.append(metrics["accuracy"])

        mean_acc = float(np.mean(accuracies))
        std_acc = float(np.std(accuracies, ddof=1))

        all_results[str(n)] = {
            "split_accuracies": accuracies,
            "mean_accuracy": mean_acc,
            "std_accuracy": std_acc
        }

        print(f"\nN = {n}")
        print(f"Mean accuracy: {mean_acc * 100:.2f}%")
        print(f"Std accuracy: {std_acc * 100:.2f}%")

    summary_path = ACTIVITY2_RESULTS_DIR / "activity2_prototype_comparison.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 55)
    print("PROTOTYPE NUMBER COMPARISON")
    print("=" * 55)

    for n, result in all_results.items():
        print(
            f"N={n:>4}: "
            f"{result['mean_accuracy'] * 100:.2f}% "
            f"+/- {result['std_accuracy'] * 100:.2f}%"
        )

    print(f"\nResults saved to: {summary_path}")


if __name__ == "__main__":
    main()
