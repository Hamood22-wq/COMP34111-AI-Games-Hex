
import argparse
import csv
import math
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_BIASES = [
    0.001,
    0.0005,
    0.00025,
    0.000125,
    0.0000625,
]

GAMES_PER_BIAS = 50
BASE_SEED = 20261211

GROUP_DIR = Path(__file__).resolve().parent
ROOT_DIR = GROUP_DIR.parents[1]

RESULTS_FILE = GROUP_DIR / "rave_bias_bad_values.csv"

RAVE_AGENT = "agents.Group023.TestAgent MCTSRave"
BASE_AGENT = "agents.Group023.TestAgent MCTSBase"

CSV_FIELDS = [
    "bias",
    "game",
    "rave_colour",
    "winner",
    "status",
    "seed",
    "return_code",
]


def format_time(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    if hours:
        return f"{hours}h {minutes}m {seconds}s"

    return f"{minutes}m {seconds}s"


def show_progress(completed, total, bias, rave_wins, base_wins,
                  start_time):

    elapsed = time.monotonic() - start_time
    average_time = elapsed / completed if completed else 0
    remaining = average_time * (total - completed)
    percentage = completed / total * 100

    bar_length = 30
    filled = int(bar_length * completed / total)
    bar = "#" * filled + "-" * (bar_length - filled)

    message = (
        f"\r[{bar}] {percentage:5.1f}% "
        f"| {completed}/{total} games "
        f"| Bias: {bias:g} "
        f"| RAVE: {rave_wins} "
        f"| BASE: {base_wins} "
        f"| Elapsed: {format_time(elapsed)} "
        f"| ETA: {format_time(remaining)}"
    )

    print(message, end="", flush=True)


def run_game(bias, game_number, bias_index):

    # Alternate RAVE between Red and Blue.
    rave_is_red = game_number % 2 == 1

    if rave_is_red:
        player1 = RAVE_AGENT
        player1_name = "RAVE"
        player2 = BASE_AGENT
        player2_name = "BASE"
        rave_colour = "RED"
    else:
        player1 = BASE_AGENT
        player1_name = "BASE"
        player2 = RAVE_AGENT
        player2_name = "RAVE"
        rave_colour = "BLUE"

    seed = BASE_SEED + bias_index * 1000 + game_number

    bias_label = format(bias, ".8g").replace(".", "p")
    game_log = (
        GROUP_DIR
        / f".temporary_game_{bias_label}_{game_number:03d}.log"
    )

    env = os.environ.copy()
    env["RAVE_BIAS"] = str(bias)

    command = [
        sys.executable,
        str(ROOT_DIR / "Hex.py"),
        "-p1", player1,
        "-p1Name", player1_name,
        "-p2", player2,
        "-p2Name", player2_name,
        "-l", str(game_log),
        "--seed", str(seed),
    ]

    try:
        process = subprocess.run(
            command,
            cwd=ROOT_DIR,
            env=env,
            capture_output=True,
            text=True,
        )

        winner = "UNKNOWN"
        status = "UNKNOWN"

        if game_log.exists():
            for line in game_log.read_text(
                encoding="utf-8"
            ).splitlines():

                if line.startswith("winner,"):
                    parts = line.split(",", 2)

                    if len(parts) == 3:
                        winner = parts[1]
                        status = parts[2]

                    break

        return {
            "bias": bias,
            "game": game_number,
            "rave_colour": rave_colour,
            "winner": winner,
            "status": status,
            "seed": seed,
            "return_code": process.returncode,
        }

    finally:
        # Keep only the CSV results, not individual game logs.
        if game_log.exists():
            game_log.unlink()


def main():

    parser = argparse.ArgumentParser(
        description="Compare RAVE bias values against baseline MCTS."
    )

    parser.add_argument(
        "--biases",
        nargs="+",
        type=float,
        default=DEFAULT_BIASES,
    )

    parser.add_argument(
        "--games-per-bias",
        type=int,
        default=GAMES_PER_BIAS,
    )

    args = parser.parse_args()

    if args.games_per_bias <= 0:
        parser.error("--games-per-bias must be positive")

    if not args.biases or any(
        bias < 0 or not math.isfinite(bias)
        for bias in args.biases
    ):
        parser.error("Bias values must be finite and non-negative")

    total_games = len(args.biases) * args.games_per_bias
    completed_games = 0
    experiment_start = time.monotonic()

    rave_wins = 0
    base_wins = 0

    print(f"Starting experiment: {total_games} games")
    print(f"CSV results: {RESULTS_FILE}\n")

    with RESULTS_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_FIELDS,
        )

        writer.writeheader()
        csv_file.flush()

        for bias_index, bias in enumerate(args.biases):

            bias_rave_wins = 0
            bias_base_wins = 0

            print(f"\nTesting RAVE bias: {bias:g}")

            for game_number in range(
                1, args.games_per_bias + 1
            ):

                result = run_game(
                    bias,
                    game_number,
                    bias_index,
                )

                writer.writerow(result)
                csv_file.flush()

                winner = result["winner"]

                if winner == "RAVE":
                    rave_wins += 1
                    bias_rave_wins += 1

                elif winner == "BASE":
                    base_wins += 1
                    bias_base_wins += 1

                completed_games += 1

                show_progress(
                    completed_games,
                    total_games,
                    bias,
                    bias_rave_wins,
                    bias_base_wins,
                    experiment_start,
                )

                if result["return_code"] != 0:
                    print(
                        f"\nWARNING: Game {game_number} "
                        f"exited with code "
                        f"{result['return_code']}"
                    )

                if winner == "UNKNOWN":
                    print(
                        f"\nWARNING: Could not identify winner "
                        f"for bias {bias:g}, game {game_number}"
                    )

    total_elapsed = time.monotonic() - experiment_start

    valid_games = rave_wins + base_wins
    overall_rate = (
        rave_wins / valid_games * 100
        if valid_games else 0
    )

    print("\n\nEXPERIMENT FINISHED")
    print(f"Games completed: {completed_games}")
    print(f"RAVE wins: {rave_wins}")
    print(f"Baseline wins: {base_wins}")
    print(f"Unknown results: {completed_games - valid_games}")
    print(f"Overall RAVE win rate: {overall_rate:.2f}%")
    print(f"Total time: {format_time(total_elapsed)}")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
