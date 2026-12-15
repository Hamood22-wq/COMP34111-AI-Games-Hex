import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

BRIDGE_WEIGHT_COMBINATIONS = [
    (-10, 10, -5, 5),
    (-15, 15, -10, 10),
    (-5, 5, -10, 10),
    (-15, 10, -10, 5),
    (-10, 15, -5, 10),
]

GAMES_PER_COMBINATION = 100
BASE_SEED = 20261214

EXPLORATION = 1.41421356237
BRIDGE_BIAS = 0.1

GROUP_DIR = Path(__file__).resolve().parent
ROOT_DIR = GROUP_DIR.parents[1]

RESULTS_FILE = GROUP_DIR / "bridge_weight_results.csv"

BRIDGE_AGENT = "agents.Group023.TestAgent MCTSBridge"
BASE_AGENT = "agents.Group023.TestAgent MCTSBase"

CSV_FIELDS = [
    "bridge_preserve",
    "bridge_complete",
    "op_bridge_avoid",
    "op_bridge_block",
    "game",
    "candidate_colour",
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


def show_progress(completed, total, weights,
                  candidate_wins, fixed_wins, start_time):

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
        f"| Weights: {weights} "
        f"| Bridge: {candidate_wins} "
        f"| Base: {fixed_wins} "
        f"| Elapsed: {format_time(elapsed)} "
        f"| ETA: {format_time(remaining)}"
    )

    print(message, end="", flush=True)


def run_game(weights, game_number, combination_index):

    # Alternate the bridge agent between Red and Blue.
    candidate_is_red = game_number % 2 == 1

    if candidate_is_red:
        player1 = BRIDGE_AGENT
        player1_name = "BRIDGE"
        player2 = BASE_AGENT
        player2_name = "BASE"
        candidate_colour = "RED"
    else:
        player1 = BASE_AGENT
        player1_name = "BASE"
        player2 = BRIDGE_AGENT
        player2_name = "BRIDGE"
        candidate_colour = "BLUE"

    seed = BASE_SEED + combination_index * 1000 + game_number

    preserve, complete, avoid, block = weights

    game_log = (
        GROUP_DIR
        / f".temporary_bridge_{combination_index + 1}_{game_number:03d}.log"
    )

    env = os.environ.copy()

    # Fixed settings for the bridge agent.
    env["BRIDGE_EXPLORATION"] = str(EXPLORATION)
    env["BRIDGE_BIAS"] = str(BRIDGE_BIAS)

    # The bridge executable reads these four values.
    # The base executable ignores them.
    env["BRIDGE_PRESERVE"] = str(preserve)
    env["BRIDGE_COMPLETE"] = str(complete)
    env["OP_BRIDGE_AVOID"] = str(avoid)
    env["OP_BRIDGE_BLOCK"] = str(block)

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
            "bridge_preserve": preserve,
            "bridge_complete": complete,
            "op_bridge_avoid": avoid,
            "op_bridge_block": block,
            "game": game_number,
            "candidate_colour": candidate_colour,
            "winner": winner,
            "status": status,
            "seed": seed,
            "return_code": process.returncode,
        }

    finally:
        if game_log.exists():
            game_log.unlink()


def main():

    parser = argparse.ArgumentParser(
        description="Compare five MCTS bridge-weight combinations."
    )

    parser.add_argument(
        "--games-per-combination",
        type=int,
        default=GAMES_PER_COMBINATION,
    )

    args = parser.parse_args()

    if args.games_per_combination <= 0:
        parser.error("--games-per-combination must be positive")

    if args.games_per_combination % 2 != 0:
        parser.error(
            "--games-per-combination must be even so each agent "
            "gets an equal number of Red and Blue games"
        )

    total_games = (
        len(BRIDGE_WEIGHT_COMBINATIONS)
        * args.games_per_combination
    )

    games_per_colour = args.games_per_combination // 2

    completed_games = 0
    experiment_start = time.monotonic()

    candidate_wins = 0
    fixed_wins = 0

    print(f"Starting experiment: {total_games} games")
    print(f"Bridge agent: {BRIDGE_AGENT}")
    print(f"Base opponent: {BASE_AGENT}")
    print(f"Exploration constant: {EXPLORATION}")
    print(f"Bridge bias: {BRIDGE_BIAS}")
    print(f"Games per combination: {args.games_per_combination}")
    print(f"Games as Red: {games_per_colour}")
    print(f"Games as Blue: {games_per_colour}")
    print(f"CSV results: {RESULTS_FILE}\n")

    print("Bridge weight combinations:")
    for index, weights in enumerate(
        BRIDGE_WEIGHT_COMBINATIONS, start=1
    ):
        print(f"  {index}: {weights}")

    with RESULTS_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_FIELDS,
        )

        writer.writeheader()
        csv_file.flush()

        for combination_index, weights in enumerate(
            BRIDGE_WEIGHT_COMBINATIONS
        ):

            constant_candidate_wins = 0
            constant_fixed_wins = 0

            preserve, complete, avoid, block = weights

            print(
                f"\nTesting bridge weights: "
                f"{preserve}, {complete}, {avoid}, {block}"
            )

            for game_number in range(
                1, args.games_per_combination + 1
            ):

                result = run_game(
                    weights,
                    game_number,
                    combination_index,
                )

                writer.writerow(result)
                csv_file.flush()

                winner = result["winner"]

                if winner == "BRIDGE":
                    candidate_wins += 1
                    constant_candidate_wins += 1

                elif winner == "BASE":
                    fixed_wins += 1
                    constant_fixed_wins += 1

                completed_games += 1

                show_progress(
                    completed_games,
                    total_games,
                    weights,
                    constant_candidate_wins,
                    constant_fixed_wins,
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
                        f"for weights {weights}, "
                        f"game {game_number}"
                    )

            valid = constant_candidate_wins + constant_fixed_wins
            win_rate = (
                constant_candidate_wins / valid * 100
                if valid else 0
            )

            print(
                f"\nCombination finished: "
                f"Bridge {constant_candidate_wins}, "
                f"Base {constant_fixed_wins}, "
                f"Unknown {args.games_per_combination - valid}, "
                f"Bridge win rate {win_rate:.2f}%"
            )

    total_elapsed = time.monotonic() - experiment_start

    valid_games = candidate_wins + fixed_wins

    overall_rate = (
        candidate_wins / valid_games * 100
        if valid_games else 0
    )

    print("\n\nEXPERIMENT FINISHED")
    print(f"Games completed: {completed_games}")
    print(f"Bridge agent wins: {candidate_wins}")
    print(f"Base agent wins: {fixed_wins}")
    print(f"Unknown results: {completed_games - valid_games}")
    print(f"Bridge agent win rate: {overall_rate:.2f}%")
    print(f"Total time: {format_time(total_elapsed)}")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
