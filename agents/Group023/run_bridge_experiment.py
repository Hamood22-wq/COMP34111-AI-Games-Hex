import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

GAMES = 100
BASE_SEED = 20261214

GROUP_DIR = Path(__file__).resolve().parent
ROOT_DIR = GROUP_DIR.parents[1]

RESULTS_FILE = GROUP_DIR / "bridge_vs_base_results.csv"

BRIDGE_AGENT = "agents.Group023.TestAgent MCTSBridge"
BASE_AGENT = "agents.Group023.TestAgent MCTSBase"

CSV_FIELDS = [
    "game",
    "bridge_colour",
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


def show_progress(completed, total, bridge_wins, base_wins, start_time):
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
        f"| BRIDGE: {bridge_wins} "
        f"| BASE: {base_wins} "
        f"| Elapsed: {format_time(elapsed)} "
        f"| ETA: {format_time(remaining)}"
    )

    print(message, end="", flush=True)


def read_result(game_log):
    winner = "UNKNOWN"
    status = "UNKNOWN"

    if game_log.exists():
        for line in game_log.read_text(encoding="utf-8").splitlines():
            if line.startswith("winner,"):
                parts = line.split(",", 2)
                if len(parts) == 3:
                    winner = parts[1]
                    status = parts[2]
                break

    return winner, status


def run_game(game_number):
    # Alternate Bridge between Red and Blue.
    bridge_is_red = game_number % 2 == 1

    if bridge_is_red:
        player1 = BRIDGE_AGENT
        player1_name = "BRIDGE"
        player2 = BASE_AGENT
        player2_name = "BASE"
        bridge_colour = "RED"
    else:
        player1 = BASE_AGENT
        player1_name = "BASE"
        player2 = BRIDGE_AGENT
        player2_name = "BRIDGE"
        bridge_colour = "BLUE"

    seed = BASE_SEED + game_number
    game_log = GROUP_DIR / f".temporary_bridge_game_{game_number:03d}.log"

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

        winner, status = read_result(game_log)

        if process.returncode != 0:
            print(
                f"\nWARNING: Game {game_number} exited "
                f"with code {process.returncode}"
            )
            if process.stderr:
                print(process.stderr[-3000:])

        if winner == "UNKNOWN":
            print(f"\nWARNING: Could not identify winner for game {game_number}")
            if process.stdout:
                print(process.stdout[-2000:])
            if process.stderr:
                print(process.stderr[-2000:])

        return {
            "game": game_number,
            "bridge_colour": bridge_colour,
            "winner": winner,
            "status": status,
            "seed": seed,
            "return_code": process.returncode,
        }

    finally:
        # The CSV is the permanent record; remove temporary game logs.
        if game_log.exists():
            game_log.unlink()


def main():
    parser = argparse.ArgumentParser(
        description="Run Bridge MCTS against baseline MCTS."
    )
    parser.add_argument(
        "--games",
        type=int,
        default=GAMES,
        help=f"Number of games to run (default: {GAMES})",
    )
    args = parser.parse_args()

    if args.games <= 0:
        parser.error("--games must be positive")

    bridge_exe = GROUP_DIR / "cpp" / "hex_bridge"
    base_exe = GROUP_DIR / "cpp" / "hex_base"

    missing = [str(path) for path in (bridge_exe, base_exe) if not path.is_file()]
    if missing:
        parser.error(
            "Missing agent executable(s): "
            + ", ".join(missing)
            + ". Build both executables before running the experiment."
        )

    total_games = args.games
    completed_games = 0
    experiment_start = time.monotonic()

    bridge_wins = 0
    base_wins = 0
    unknown_results = 0
    bridge_red_wins = 0
    bridge_blue_wins = 0

    print("=" * 70)
    print("BRIDGE MCTS vs BASELINE MCTS")
    print("=" * 70)
    print(f"Games: {total_games}")
    print("Colours: alternating (approximately half Red, half Blue)")
    print(f"CSV results: {RESULTS_FILE}\n")

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        csv_file.flush()

        for game_number in range(1, total_games + 1):
            result = run_game(game_number)

            writer.writerow(result)
            csv_file.flush()

            winner = result["winner"]

            if winner == "BRIDGE":
                bridge_wins += 1
                if result["bridge_colour"] == "RED":
                    bridge_red_wins += 1
                else:
                    bridge_blue_wins += 1
            elif winner == "BASE":
                base_wins += 1
            else:
                unknown_results += 1

            completed_games += 1

            # Print a separate result line for every game, then update the tally.
            print(
                f"Game {game_number:03d}/{total_games} | "
                f"Winner: {winner:<7} | "
                f"Bridge {bridge_wins} - {base_wins} Base "
                f"| Bridge colour: {result['bridge_colour']}",
                flush=True,
            )

            show_progress(
                completed_games,
                total_games,
                bridge_wins,
                base_wins,
                experiment_start,
            )

    total_elapsed = time.monotonic() - experiment_start
    decisive_games = bridge_wins + base_wins
    bridge_win_rate = (
        bridge_wins / decisive_games * 100 if decisive_games else 0
    )

    print("\n\n" + "=" * 70)
    print("EXPERIMENT FINISHED")
    print("=" * 70)
    print(f"Games completed: {completed_games}")
    print(f"Bridge wins: {bridge_wins}")
    print(f"  Bridge as Red: {bridge_red_wins}")
    print(f"  Bridge as Blue: {bridge_blue_wins}")
    print(f"Base wins: {base_wins}")
    print(f"Unknown results: {unknown_results}")
    print(f"Bridge win rate (decisive games): {bridge_win_rate:.2f}%")
    print(f"Total time: {format_time(total_elapsed)}")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
