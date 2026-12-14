
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

GAMES_PER_WEIGHT = 50
BASE_SEED = 20261212

GROUP_DIR = Path(__file__).resolve().parent
ROOT_DIR = GROUP_DIR.parents[1]
RESULTS_FILE = GROUP_DIR / "ladder_weight_results.csv"

BASE_AGENT = "agents.Group023.TestAgent MCTSBase"

LADDER_AGENTS = [
    ("0.25", "MCTSLadder025", "LADDER_025"),
    ("0.5", "MCTSLadder05", "LADDER_05"),
    ("1", "MCTSLadder1", "LADDER_1"),
    ("5", "MCTSLadder5", "LADDER_5"),
    ("10", "MCTSLadder10", "LADDER_10"),
]

CSV_FIELDS = [
    "weight",
    "game",
    "ladder_colour",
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


def run_game(weight, agent_class, ladder_name, game_number):
    ladder_is_red = game_number % 2 == 1

    if ladder_is_red:
        player1 = f"agents.Group023.TestAgent {agent_class}"
        player1_name = ladder_name
        player2 = BASE_AGENT
        player2_name = "BASE"
        ladder_colour = "RED"
    else:
        player1 = BASE_AGENT
        player1_name = "BASE"
        player2 = f"agents.Group023.TestAgent {agent_class}"
        player2_name = ladder_name
        ladder_colour = "BLUE"

    # Same seed sequence for every weight, allowing paired comparisons.
    seed = BASE_SEED + game_number

    safe_weight = weight.replace(".", "_")
    game_log = GROUP_DIR / (
        f".temporary_ladder_{safe_weight}_{game_number:03d}.log"
    )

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

        if process.returncode != 0:
            print(
                f"\nWeight {weight}, game {game_number} "
                f"exited with code {process.returncode}."
            )

            if process.stderr:
                print(process.stderr[-2000:])

        return {
            "weight": weight,
            "game": game_number,
            "ladder_colour": ladder_colour,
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
        description="Compare five ladder heuristic weights against baseline MCTS."
    )

    parser.add_argument(
        "--games",
        type=int,
        default=GAMES_PER_WEIGHT,
        help="Games per weight (default: 50)",
    )

    args = parser.parse_args()

    if args.games <= 0:
        parser.error("--games must be positive")

    total_games = args.games * len(LADDER_AGENTS)
    start = time.monotonic()

    overall_results = {}

    print("LADDER WEIGHT EXPERIMENT")
    print(f"Weights: {', '.join(w for w, _, _ in LADDER_AGENTS)}")
    print(f"Games per weight: {args.games}")
    print(f"Total games: {total_games}")
    print(f"Results: {RESULTS_FILE}")

    with RESULTS_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_FIELDS,
        )

        writer.writeheader()
        csv_file.flush()

        for weight, agent_class, ladder_name in LADDER_AGENTS:

            ladder_wins = 0
            base_wins = 0
            unknown = 0

            print(f"\n{'=' * 45}")
            print(f"TESTING LADDER WEIGHT: {weight}")
            print(f"{'=' * 45}")

            for game_number in range(1, args.games + 1):

                result = run_game(
                    weight,
                    agent_class,
                    ladder_name,
                    game_number,
                )

                writer.writerow(result)
                csv_file.flush()

                if result["winner"] == ladder_name:
                    ladder_wins += 1
                elif result["winner"] == "BASE":
                    base_wins += 1
                else:
                    unknown += 1

                elapsed = time.monotonic() - start

                print(
                    f"Weight {weight} | "
                    f"Game {game_number}/{args.games} | "
                    f"Ladder {ladder_wins} - Base {base_wins} | "
                    f"Unknown {unknown} | "
                    f"Elapsed {format_time(elapsed)}",
                    flush=True,
                )

            decisive = ladder_wins + base_wins
            win_rate = (
                ladder_wins / decisive * 100
                if decisive else 0
            )

            overall_results[weight] = {
                "ladder_wins": ladder_wins,
                "base_wins": base_wins,
                "unknown": unknown,
                "win_rate": win_rate,
            }

            print(f"\nWEIGHT {weight} FINISHED")
            print(f"Ladder wins: {ladder_wins}")
            print(f"Base wins: {base_wins}")
            print(f"Unknown: {unknown}")
            print(f"Ladder win rate: {win_rate:.1f}%")

    print("\n" + "=" * 45)
    print("FINAL RESULTS")
    print("=" * 45)

    print(
        f"{'Weight':<12}"
        f"{'Ladder':<12}"
        f"{'Base':<12}"
        f"{'Unknown':<12}"
        f"{'Win rate':<12}"
    )

    for weight, results in overall_results.items():
        print(
            f"{weight:<12}"
            f"{results['ladder_wins']:<12}"
            f"{results['base_wins']:<12}"
            f"{results['unknown']:<12}"
            f"{results['win_rate']:.1f}%"
        )

    print(f"\nTotal elapsed: {format_time(time.monotonic() - start)}")
    print(f"CSV saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
