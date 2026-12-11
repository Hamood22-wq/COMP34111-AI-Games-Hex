
import argparse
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

LOG_DIR = GROUP_DIR / "rave_experiment_logs"
SUMMARY_FILE = GROUP_DIR / "rave_bias_results.txt"

RAVE_AGENT = "agents.Group023.TestAgent MCTSRave"
BASE_AGENT = "agents.Group023.TestAgent MCTSBase"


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

    average_time = (
        elapsed / completed if completed else 0
    )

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

    # Odd games: RAVE starts Red.
    # Even games: RAVE starts Blue.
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
    log_name = f"bias_{bias_label}_game_{game_number:03d}"

    game_log = LOG_DIR / f"{log_name}.log"
    console_log = LOG_DIR / f"{log_name}_console.txt"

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

    process = subprocess.run(
        command,
        cwd=ROOT_DIR,
        env=env,
        capture_output=True,
        text=True,
    )

    console_log.write_text(
        process.stdout + "\n--- STDERR ---\n" + process.stderr,
        encoding="utf-8",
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
        "game": game_number,
        "bias": bias,
        "rave_colour": rave_colour,
        "winner": winner,
        "status": status,
        "seed": seed,
        "return_code": process.returncode,
        "log": str(game_log.relative_to(GROUP_DIR)),
    }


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
        bias < 0 or not __import__("math").isfinite(bias)
        for bias in args.biases
    ):
        parser.error("Bias values must be finite and non-negative")

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    total_games = len(args.biases) * args.games_per_bias
    completed_games = 0

    experiment_start = time.monotonic()

    with SUMMARY_FILE.open("w", encoding="utf-8") as summary:

        summary.write("RAVE BIAS EXPERIMENT\n")
        summary.write("===================\n")
        summary.write(f"Games per bias: {args.games_per_bias}\n")
        summary.write(f"Bias values: {args.biases}\n")
        summary.write("Opponent: Basic MCTS baseline\n\n")
        summary.flush()

        print(f"Starting experiment: {total_games} games")
        print(f"Results will be saved to: {SUMMARY_FILE}\n")

        for bias_index, bias in enumerate(args.biases):

            rave_wins = 0
            base_wins = 0
            unknown = 0

            red_wins = 0
            blue_wins = 0

            summary.write(f"\nBIAS: {bias}\n")
            summary.write("-" * 50 + "\n")
            summary.flush()

            print(f"\nTesting RAVE bias: {bias:g}")

            for game_number in range(
                1, args.games_per_bias + 1
            ):

                result = run_game(
                    bias,
                    game_number,
                    bias_index,
                )

                winner = result["winner"]

                if winner == "RAVE":
                    rave_wins += 1

                    if result["rave_colour"] == "RED":
                        red_wins += 1
                    else:
                        blue_wins += 1

                elif winner == "BASE":
                    base_wins += 1

                else:
                    unknown += 1

                completed_games += 1

                line = (
                    f"Game {game_number:03d} | "
                    f"RAVE started {result['rave_colour']} | "
                    f"Winner: {winner} | "
                    f"Status: {result['status']} | "
                    f"Seed: {result['seed']} | "
                    f"Exit code: {result['return_code']} | "
                    f"Log: {result['log']}\n"
                )

                summary.write(line)
                summary.flush()

                show_progress(
                    completed_games,
                    total_games,
                    bias,
                    rave_wins,
                    base_wins,
                    experiment_start,
                )

                if result["return_code"] != 0:
                    print(
                        f"\nWARNING: Game {game_number} "
                        f"exited with code {result['return_code']}"
                    )

            completed = rave_wins + base_wins

            win_percentage = (
                rave_wins / completed * 100
                if completed else 0.0
            )

            red_games = (args.games_per_bias + 1) // 2
            blue_games = args.games_per_bias // 2

            red_percentage = (
                red_wins / red_games * 100
                if red_games else 0.0
            )

            blue_percentage = (
                blue_wins / blue_games * 100
                if blue_games else 0.0
            )

            summary.write("\nRESULTS\n")
            summary.write(f"RAVE wins: {rave_wins}\n")
            summary.write(f"Baseline wins: {base_wins}\n")
            summary.write(f"Unknown results: {unknown}\n")
            summary.write(
                f"RAVE overall win rate: {win_percentage:.2f}% "
                f"({rave_wins}/{completed})\n"
            )
            summary.write(
                f"RAVE wins as Red: {red_wins} "
                f"({red_percentage:.2f}%)\n"
            )
            summary.write(
                f"RAVE wins as Blue: {blue_wins} "
                f"({blue_percentage:.2f}%)\n"
            )
            summary.write("\n")
            summary.flush()

            print(
                f"\nBias {bias:g} finished: "
                f"RAVE {rave_wins}, BASE {base_wins}, "
                f"Unknown {unknown}, "
                f"Win rate {win_percentage:.2f}%"
            )

    total_elapsed = time.monotonic() - experiment_start

    print("\n\nEXPERIMENT FINISHED")
    print(f"Total games: {completed_games}")
    print(f"Total time: {format_time(total_elapsed)}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Individual logs: {LOG_DIR}")


if __name__ == "__main__":
    main()
