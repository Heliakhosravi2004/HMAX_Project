
import csv
import json
import re
import statistics
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "activity2"

SPLITS = [1, 2, 3]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def find_accuracy_values(data, prefix=""):
    """
    Recursively find numeric fields whose names contain 'accuracy'.
    This supports both simple metrics files and nested Shift/Scale results.
    """
    found = []

    if isinstance(data, dict):
        for key, value in data.items():
            current_path = f"{prefix}.{key}" if prefix else str(key)

            if (
                "accuracy" in str(key).lower()
                and "classification_report" not in current_path.lower()
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                found.append((current_path, float(value)))

            else:
                found.extend(
                    find_accuracy_values(value, current_path)
                )

    elif isinstance(data, list):
        for index, value in enumerate(data):
            current_path = f"{prefix}[{index}]"
            found.extend(
                find_accuracy_values(value, current_path)
            )

    return found


def experiment_name_from_filename(filename):
    name = filename.replace(".json", "")

    name = re.sub(r"_split\d+", "", name)
    name = name.replace("_metrics", "")

    return name


def collect_split_results():
    grouped = {}

    json_files = sorted(
        RESULTS_DIR.glob("activity2*split*.json")
    )

    for path in json_files:
        match = re.search(r"split(\d+)", path.name)

        if not match:
            continue

        split_number = int(match.group(1))

        if split_number not in SPLITS:
            continue

        data = load_json(path)
        accuracy_values = find_accuracy_values(data)

        experiment = experiment_name_from_filename(path.name)

        for metric_path, accuracy in accuracy_values:
            key = (experiment, metric_path)

            grouped.setdefault(key, {})
            grouped[key][split_number] = accuracy

    return grouped


def build_summary_rows(grouped):
    rows = []

    for (experiment, metric_path), split_values in sorted(grouped.items()):
        values = [
            split_values[split]
            for split in SPLITS
            if split in split_values
        ]

        if not values:
            continue

        mean_accuracy = statistics.mean(values)

        std_accuracy = (
            statistics.stdev(values)
            if len(values) >= 2
            else 0.0
        )

        row = {
            "experiment": experiment,
            "metric": metric_path,
            "number_of_splits": len(values),
            "mean_accuracy": mean_accuracy,
            "std_accuracy": std_accuracy,
        }

        for split in SPLITS:
            row[f"split_{split}"] = split_values.get(split)

        rows.append(row)

    return rows


def load_beta_results():
    path = RESULTS_DIR / "beta_cv_results.csv"

    if not path.exists():
        print("Beta CV CSV not found.")
        return []

    beta_rows = []

    with open(path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            beta_rows.append({
                "beta": float(row["beta"]),
                "mean_accuracy": float(row["mean_accuracy"]),
                "std_accuracy": float(row["std_accuracy"]),
            })

    return beta_rows


def save_csv(rows, path):
    if not rows:
        print("No summary rows available for CSV.")
        return

    fieldnames = [
        "experiment",
        "metric",
        "number_of_splits",
        "mean_accuracy",
        "std_accuracy",
        "split_1",
        "split_2",
        "split_3",
    ]

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def save_markdown(rows, beta_rows, path):
    lines = []

    lines.append("# Activity 2 - Final Results")
    lines.append("")
    lines.append(
        "Mean and standard deviation are calculated across available splits."
    )
    lines.append("")
    lines.append(
        "Standard deviation uses the sample standard deviation "
        "(ddof=1)."
    )
    lines.append("")

    lines.append("## Classification and robustness experiments")
    lines.append("")
    lines.append(
        "| Experiment | Metric | Splits | Mean Accuracy | Std |"
    )
    lines.append("|---|---|---:|---:|---:|")

    for row in rows:
        mean_percent = row["mean_accuracy"] * 100
        std_percent = row["std_accuracy"] * 100

        lines.append(
            f"| {row['experiment']} "
            f"| {row['metric']} "
            f"| {row['number_of_splits']} "
            f"| {mean_percent:.2f}% "
            f"| {std_percent:.2f} pp |"
        )

    lines.append("")
    lines.append("## Beta cross-validation")
    lines.append("")

    if beta_rows:
        lines.append(
            "| Beta | Mean Validation Accuracy | Std |"
        )
        lines.append("|---:|---:|---:|")

        for row in beta_rows:
            lines.append(
                f"| {row['beta']} "
                f"| {row['mean_accuracy'] * 100:.2f}% "
                f"| {row['std_accuracy'] * 100:.2f} pp |"
            )

        best = max(
            beta_rows,
            key=lambda item: item["mean_accuracy"],
        )

        lines.append("")
        lines.append(
            f"Best tested Beta: **{best['beta']}** "
            f"with mean validation accuracy "
            f"**{best['mean_accuracy'] * 100:.2f}%**."
        )

    else:
        lines.append("Beta CV results were not found.")

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Accuracy values are taken from the saved experiment outputs."
    )
    lines.append(
        "- The number of available splits is shown for each metric."
    )
    lines.append(
        "- Beta CV standard deviation is retained as saved in its CSV."
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def print_required_results(rows, beta_rows):
    lookup = {
        (row["experiment"], row["metric"]): row
        for row in rows
    }

    def get_result(experiment, metric):
        return lookup.get((experiment, metric))

    def show_result(label, experiment, metric):
        row = get_result(experiment, metric)

        if row is None:
            print(f"{label:<35} NOT FOUND")
            return

        mean = row["mean_accuracy"] * 100
        std = row["std_accuracy"] * 100

        print(
            f"{label:<35} "
            f"{mean:>7.2f}%  +/- {std:.2f} pp"
        )

    def show_metric(label, experiment, metric):
        row = get_result(experiment, metric)

        if row is None:
            print(f"{label:<35} NOT FOUND")
            return

        print(
            f"{label:<35} "
            f"{row['mean_accuracy'] * 100:>7.2f}%  "
            f"+/- {row['std_accuracy'] * 100:.2f} pp"
        )

    print("\n" + "=" * 68)
    print("              ACTIVITY 2 - FINAL RESULTS")
    print("=" * 68)

    print("\n[1] DATASET")
    print("Classes: 5")
    print("Classes: Faces, Motorbikes, Airplanes, Side-car, Leopards")
    print("Training images per class: 30")
    print("Testing images per class: 50")
    print("Training images per split: 150")
    print("Testing images per split: 250")
    print("Independent splits: 3")

    print("\n[2] HMAX - PROTOTYPE COUNT")
    print(f"{'Prototypes':<15} {'Mean Accuracy':<20} {'Std'}")

    for n in [12, 52, 200, 1000]:
        row = get_result(
            f"activity2_N{n}",
            "accuracy",
        )

        if row is None:
            print(f"{n:<15} NOT FOUND")
        else:
            print(
                f"{n:<15} "
                f"{row['mean_accuracy'] * 100:>7.2f}%"
                f"{'':<12}"
                f"{row['std_accuracy'] * 100:.2f} pp"
            )

    print("\n[3] BETA CROSS-VALIDATION")
    print(f"{'Beta':<15} {'Mean Accuracy':<20} {'Std'}")

    for row in beta_rows:
        print(
            f"{row['beta']:<15g} "
            f"{row['mean_accuracy'] * 100:>7.2f}%"
            f"{'':<12}"
            f"{row['std_accuracy'] * 100:.2f} pp"
        )

    if beta_rows:
        best_accuracy = max(
            row["mean_accuracy"] for row in beta_rows
        )
        best_betas = [
            row["beta"]
            for row in beta_rows
            if abs(row["mean_accuracy"] - best_accuracy) < 1e-12
        ]

        print(
            "Best Beta:",
            ", ".join(str(beta) for beta in best_betas),
            f"({best_accuracy * 100:.2f}%)",
        )

    print("\n[4] CLASSIFICATION METHOD COMPARISON")
    show_result(
        "Raw Pixels",
        "activity2_raw_pixels",
        "accuracy",
    )
    show_result(
        "C1 baseline",
        "activity2_c1_baseline",
        "accuracy",
    )
    show_result(
        "HMAX (N=200)",
        "activity2_N200",
        "accuracy",
    )
    show_result(
        "HMAX (N=1000)",
        "activity2_N1000",
        "accuracy",
    )

    print("\n[5] NOISE AND SINGLE-CLASS PROTOTYPES")
    show_result(
        "HMAX with noise (N=200)",
        "activity2_noisy_N200",
        "accuracy",
    )
    show_result(
        "Faces-only prototypes (N=200)",
        "activity2_single_Faces_N200",
        "accuracy",
    )

    print("\n[6] SCALE ROBUSTNESS")
    print("Mean accuracy across 3 splits:")

    for method, name in [
        ("HMAX", "hmax"),
        ("C1 baseline", "c1"),
        ("Raw Pixels", "raw"),
    ]:
        print(f"\n{method}")
        show_metric(
            "  Original",
            "activity2_scale_all",
            f"methods.{name}.original_accuracy",
        )
        show_metric(
            "  Scale 0.8",
            "activity2_scale_all",
            f"methods.{name}.scaled.0.8.accuracy",
        )
        show_metric(
            "  Scale 0.8 accuracy drop",
            "activity2_scale_all",
            f"methods.{name}.scaled.0.8.accuracy_drop",
        )
        show_metric(
            "  Scale 1.2",
            "activity2_scale_all",
            f"methods.{name}.scaled.1.2.accuracy",
        )
        show_metric(
            "  Scale 1.2 accuracy drop",
            "activity2_scale_all",
            f"methods.{name}.scaled.1.2.accuracy_drop",
        )

    print("\n[7] SHIFT ROBUSTNESS - 10 PIXELS")
    print("Mean accuracy across 3 splits:")

    for method, name in [
        ("HMAX", "hmax"),
        ("C1 baseline", "c1"),
        ("Raw Pixels", "raw"),
    ]:
        print(f"\n{method}")
        show_metric(
            "  Original",
            "activity2_shift_all",
            f"methods.{name}.original_accuracy",
        )
        show_metric(
            "  Shifted",
            "activity2_shift_all",
            f"methods.{name}.shifted_accuracy",
        )
        show_metric(
            "  Accuracy drop",
            "activity2_shift_all",
            f"methods.{name}.accuracy_drop",
        )

    print("\n" + "=" * 68)
    print("                 END OF ACTIVITY 2")
    print("=" * 68)


    

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Collecting Activity 2 results...")

    grouped = collect_split_results()
    rows = build_summary_rows(grouped)
    beta_rows = load_beta_results()

    json_path = RESULTS_DIR / "activity2_final_summary.json"
    csv_path = RESULTS_DIR / "activity2_final_summary.csv"
    markdown_path = RESULTS_DIR / "activity2_final_summary.md"

    summary = {
        "experiments": rows,
        "beta_cross_validation": beta_rows,
        "standard_deviation": "sample standard deviation (ddof=1)",
    }

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    save_csv(rows, csv_path)
    save_markdown(rows, beta_rows, markdown_path)

    print_required_results(rows, beta_rows)


if __name__ == "__main__":
    main()
