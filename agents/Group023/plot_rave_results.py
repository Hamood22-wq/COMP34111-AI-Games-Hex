
import re
from pathlib import Path

import matplotlib.pyplot as plt

GROUP_DIR = Path(__file__).resolve().parent
RESULTS_FILE = GROUP_DIR / "rave_bias_results.txt"
OUTPUT_FILE = GROUP_DIR / "rave_bias_plot.png"


def read_results():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {RESULTS_FILE}"
        )

    text = RESULTS_FILE.read_text(encoding="utf-8")

    results = []

    # Each section begins with BIAS:
    sections = re.split(r"(?=BIAS: )", text)

    for section in sections:
        bias_match = re.search(
            r"BIAS:\s*([0-9.eE+-]+)", section
        )

        overall_match = re.search(
            r"RAVE overall win rate:\s*[\d.]+%\s*"
            r"\((\d+)/(\d+)\)",
            section
        )

        red_match = re.search(
            r"RAVE wins as Red:\s*\d+\s*"
            r"\(([\d.]+)%\)",
            section
        )

        blue_match = re.search(
            r"RAVE wins as Blue:\s*\d+\s*"
            r"\(([\d.]+)%\)",
            section
        )

        if not all([
            bias_match,
            overall_match,
            red_match,
            blue_match
        ]):
            continue

        results.append({
            "bias": float(bias_match.group(1)),
            "overall": (
                int(overall_match.group(1))
                / int(overall_match.group(2)) * 100
            ),
            "red": float(red_match.group(1)),
            "blue": float(blue_match.group(1)),
        })

    if not results:
        raise ValueError(
            "No completed bias results found in the results file."
        )

    return sorted(results, key=lambda item: item["bias"])


def plot_results(results):
    biases = [r["bias"] for r in results]
    overall = [r["overall"] for r in results]
    red = [r["red"] for r in results]
    blue = [r["blue"] for r in results]

    plt.figure(figsize=(10, 6))

    plt.plot(
        biases, overall,
        marker="o",
        label="Overall win rate"
    )

    plt.plot(
        biases, red,
        marker="s",
        linestyle="--",
        label="Playing Red"
    )

    plt.plot(
        biases, blue,
        marker="^",
        linestyle="--",
        label="Playing Blue"
    )

    plt.axhline(
        y=50,
        linestyle=":",
        label="50% reference"
    )

    plt.xscale("log")
    plt.xlabel("RAVE Bias (log scale)")
    plt.ylabel("RAVE Win Rate (%)")
    plt.title("Effect of RAVE Bias on Hex Performance")

    plt.xticks(biases, [f"{b:g}" for b in biases])
    plt.ylim(0, 100)

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(OUTPUT_FILE, dpi=300)
    plt.show()

    print(f"Plot saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    results = read_results()
    plot_results(results)
