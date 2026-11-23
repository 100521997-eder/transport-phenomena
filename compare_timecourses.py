import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def existing_file(path):
    if not Path(path).is_file():
        raise argparse.ArgumentTypeError(f"CSV file not found: {path}")
    return path


def read_timecourse(path):
    with open(path, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"time_s", "Im", "Ir", "C"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"{path} contains no data rows.")
    times = [float(row["time_s"]) for row in rows]
    concentrations = [float(row["C"]) for row in rows]
    return times, concentrations


def main():
    parser = argparse.ArgumentParser(description="Compare cold- and warm-water timecourses.")
    parser.add_argument("cold_csv", type=existing_file, help="Cold-water timecourse CSV")
    parser.add_argument("warm_csv", type=existing_file, help="Warm-water timecourse CSV")
    parser.add_argument("output_png", help="Output PNG filename")
    args = parser.parse_args()

    cold_times, cold_c = read_timecourse(args.cold_csv)
    warm_times, warm_c = read_timecourse(args.warm_csv)

    plt.plot(cold_times, cold_c, marker="o", label="Cold water")
    plt.plot(warm_times, warm_c, marker="o", label="Warm water")
    plt.xlabel("Time after injection (seconds)")
    plt.ylabel("Relative concentration, C (dimensionless)")
    plt.title("Cold- and warm-water concentration over time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_png, format="png")


if __name__ == "__main__":
    main()
