
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


GROUP_DIR = Path(__file__).resolve().parent

CSV_FILES = [
    GROUP_DIR / "rave_bias_results.csv",
    GROUP_DIR / "rave_bias_bad_values.csv",
]

PLOT_FILE = GROUP_DIR / "rave_final.png"

def load_results():

    results = defaultdict(
        lambda: {
            "rave_wins": 0,
            "base_wins": 0,
            "red_wins": 0,
            "blue_wins": 0,
            "red_games": 0,
            "blue_games": 0,
        }
    )

    for csv_file in CSV_FILES:

        if not csv_file.exists():
            raise FileNotFoundError(
                f"Results file not found: {csv_file}"
            )

        with csv_file.open(
            newline="", encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                bias = float(row["bias"])
                winner = row["winner"]
                colour = row["rave_colour"]

                data = results[bias]

                if winner == "RAVE":
                    data["rave_wins"] += 1

                    if colour == "RED":
                        data["red_wins"] += 1
                    elif colour == "BLUE":
                        data["blue_wins"] += 1

                elif winner == "BASE":
                    data["base_wins"] += 1

                if winner in ("RAVE", "BASE"):

                    if colour == "RED":
                        data["red_games"] += 1
                    elif colour == "BLUE":
                        data["blue_games"] += 1

    return results


def calculate_rates(data):

    valid_games = (
        data["rave_wins"] + data["base_wins"]
    )

    overall = (
        data["rave_wins"] / valid_games * 100
        if valid_games else 0
    )

    red = (
        data["red_wins"] / data["red_games"] * 100
        if data["red_games"] else 0
    )

    blue = (
        data["blue_wins"] / data["blue_games"] * 100
        if data["blue_games"] else 0
    )

    return overall, red, blue


def main():

    results = load_results()

    if not results:
        raise ValueError("No experiment results found.")

    biases = sorted(results)

    overall_rates = []
    red_rates = []
    blue_rates = []

    print("\nCOMBINED RAVE BIAS RESULTS")
    print("=" * 60)

    for bias in biases:

        data = results[bias]

        overall, red, blue = calculate_rates(data)

        overall_rates.append(overall)
        red_rates.append(red)
        blue_rates.append(blue)

        valid_games = (
            data["rave_wins"] + data["base_wins"]
        )

        print(
            f"Bias {bias:g}: "
            f"Overall {overall:.2f}% "
            f"({data['rave_wins']}/{valid_games}), "
            f"Red {red:.2f}%, "
            f"Blue {blue:.2f}%"
        )

    # Create combined graph.
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(
        biases,
        overall_rates,
        marker="o",
        linewidth=2,
        label="Overall win rate",
    )

    ax.plot(
        biases,
        red_rates,
        marker="s",
        linestyle="--",
        label="RAVE as Red",
    )

    ax.plot(
        biases,
        blue_rates,
        marker="^",
        linestyle=":",
        label="RAVE as Blue",
    )

    ax.axhline(
        50,
        linestyle="--",
        color="grey",
        alpha=0.7,
        label="50% baseline",
    )

    # Logarithmic spacing, with exact tested values as labels.
    ax.set_xscale("log")

    ax.set_xticks(biases)
    ax.set_xticklabels(
        [format(bias, ".8g") for bias in biases],
        rotation=45,
        ha="right",
    )

    ax.set_xlabel("RAVE bias")
    ax.set_ylabel("RAVE win rate (%)")
    ax.set_title("Effect of RAVE Bias on Playing Strength")

    ax.set_ylim(0, 100)

    ax.grid(
        True,
        axis="y",
        alpha=0.3,
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        PLOT_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print(f"\nCombined plot saved to: {PLOT_FILE}")


if __name__ == "__main__":
    main()
