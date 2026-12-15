
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


GROUP_DIR = Path(__file__).resolve().parent

CSV_FILE = GROUP_DIR / "bridge_weight_results.csv"


PLOT_FILE = GROUP_DIR / "bridge_vs_base_win_rate.png"


def load_results():

    results = defaultdict(
        lambda: {
            "bridge_wins": 0,
            "base_wins": 0,
            "red_bridge_wins": 0,
            "blue_bridge_wins": 0,
            "red_games": 0,
            "blue_games": 0,
        }
    )

    if not CSV_FILE.exists():
        raise FileNotFoundError(
            f"Results file not found: {CSV_FILE}"
        )

    with CSV_FILE.open(
        newline="", encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            # Identify the experimental configuration.
            config = (
                float(row["bridge_preserve"]),
                float(row["bridge_complete"]),
                float(row["op_bridge_avoid"]),
                float(row["op_bridge_block"]),
            )

            winner = row["winner"].strip().upper()
            colour = row["candidate_colour"].strip().upper()
            status = row["status"].strip().upper()
            return_code = int(row["return_code"])

            # Ignore unsuccessful or invalid games.
            if status != "WIN" or return_code != 0:
                continue

            if winner not in ("BRIDGE", "BASE"):
                continue

            data = results[config]

            if winner == "BRIDGE":

                data["bridge_wins"] += 1

                if colour == "RED":
                    data["red_bridge_wins"] += 1

                elif colour == "BLUE":
                    data["blue_bridge_wins"] += 1

            elif winner == "BASE":
                data["base_wins"] += 1

            # Count games played in each colour.
            if colour == "RED":
                data["red_games"] += 1

            elif colour == "BLUE":
                data["blue_games"] += 1

    return results


def calculate_rates(data):

    valid_games = (
        data["bridge_wins"] + data["base_wins"]
    )

    overall = (
        data["bridge_wins"] / valid_games * 100
        if valid_games else 0
    )

    red = (
        data["red_bridge_wins"] / data["red_games"] * 100
        if data["red_games"] else 0
    )

    blue = (
        data["blue_bridge_wins"] / data["blue_games"] * 100
        if data["blue_games"] else 0
    )

    return overall, red, blue


def main():

    results = load_results()

    if not results:
        raise ValueError("No valid experiment results found.")

    configurations = sorted(results)

    overall_rates = []
    red_rates = []
    blue_rates = []

    print("\nBRIDGE VS BASE EXPERIMENT RESULTS")
    print("=" * 90)

    for config in configurations:

        data = results[config]

        overall, red, blue = calculate_rates(data)

        overall_rates.append(overall)
        red_rates.append(red)
        blue_rates.append(blue)

        valid_games = (
            data["bridge_wins"] + data["base_wins"]
        )

        preserve, complete, avoid, block = config

        print(
            f"\nConfiguration: "
            f"Preserve={preserve:g}, "
            f"Complete={complete:g}, "
            f"Avoid={avoid:g}, "
            f"Block={block:g}"
        )

        print(
            f"Overall Bridge win rate: "
            f"{overall:.2f}% "
            f"({data['bridge_wins']}/{valid_games})"
        )

        print(
            f"Bridge as Red: "
            f"{red:.2f}% "
            f"({data['red_bridge_wins']}/{data['red_games']})"
        )

        print(
            f"Bridge as Blue: "
            f"{blue:.2f}% "
            f"({data['blue_bridge_wins']}/{data['blue_games']})"
        )

        print(
            f"Base wins: {data['base_wins']}"
        )

    # Create combined graph.
    fig, ax = plt.subplots(figsize=(14, 8))

    positions = list(range(len(configurations)))

    # Overall Bridge win rate.
    ax.plot(
        positions,
        overall_rates,
        marker="o",
        linewidth=2.5,
        markersize=8,
        label="Overall Bridge win rate",
    )

    # Bridge win rate when playing as Red.
    ax.plot(
        positions,
        red_rates,
        marker="s",
        linestyle="--",
        linewidth=2,
        markersize=7,
        label="Bridge as Red",
    )

    # Bridge win rate when playing as Blue.
    ax.plot(
        positions,
        blue_rates,
        marker="^",
        linestyle=":",
        linewidth=2,
        markersize=7,
        label="Bridge as Blue",
    )

    # 50% reference line.
    ax.axhline(
        50,
        linestyle="--",
        color="grey",
        alpha=0.7,
        label="50% baseline",
    )

    # Configuration labels.
    labels = [
        (
            f"P={p:g}, C={c:g}\n"
            f"A={a:g}, B={b:g}"
        )
        for p, c, a, b in configurations
    ]

    ax.set_xticks(positions)
    ax.set_xticklabels(
        labels,
        rotation=30,
        ha="right",
    )

    ax.set_xlabel(
        "Bridge parameter configuration"
    )

    ax.set_ylabel(
        "Bridge win rate (%)"
    )

    ax.set_title(
        "Bridge vs Base: Effect of Bridge Parameters on Win Rate"
    )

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

    print(f"\nPlot saved to: {PLOT_FILE}")


if __name__ == "__main__":
    main()
