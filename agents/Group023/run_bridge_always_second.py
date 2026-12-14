import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

GAMES = 100

GROUP_DIR = Path(__file__).resolve().parent
ROOT_DIR = GROUP_DIR.parents[1]

BRIDGE_AGENT = "agents.Group023.TestAgent MCTSBridge"
BASE_AGENT = "agents.Group023.TestAgent MCTSBase"

# Set separately in each generated script.
BRIDGE_IS_PLAYER1 = False
POSITION_LABEL = "ALWAYS PLAYER 2"

RESULTS_FILE = GROUP_DIR / "bridge_always_second_results.csv"
CSV_FIELDS = [
    "game",
    "bridge_starting_colour",
    "winner",
    "status",
    "return_code",
]


def format_time(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    return f"{minutes}m {seconds}s"


def read_result(game_log):
    winner = "UNKNOWN"
    status = "UNKNOWN"

    if not game_log.exists():
        return winner, status

    for line in game_log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("winner,"):
            parts = line.split(",", 2)
            if len(parts) == 3:
                winner = parts[1].strip()
                status = parts[2].strip()
            break

    return winner, status


def run_game(game_number):
    if BRIDGE_IS_PLAYER1:
        player1, player1_name = BRIDGE_AGENT, "BRIDGE"
        player2, player2_name = BASE_AGENT, "BASE"
        bridge_starting_colour = "RED"
    else:
        player1, player1_name = BASE_AGENT, "BASE"
        player2, player2_name = BRIDGE_AGENT, "BRIDGE"
        bridge_starting_colour = "BLUE"

    game_log = GROUP_DIR / f".temporary_{POSITION_LABEL.lower()}_game_{game_number:03d}.log"

    # Remove any stale log so an old winner can never be read as this game's result.
    if game_log.exists():
        game_log.unlink()

    command = [
        sys.executable,
        str(ROOT_DIR / "Hex.py"),
        "-p1", player1,
        "-p1Name", player1_name,
        "-p2", player2,
        "-p2Name", player2_name,
        "-l", str(game_log),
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
                f"\\nWARNING: game {game_number} exited with code "
                f"{process.returncode}",
                flush=True,
            )
            if process.stderr:
                print(process.stderr[-3000:], flush=True)

        if winner not in ("BRIDGE", "BASE"):
            print(
                f"\\nWARNING: game {game_number} has unrecognised winner "
                f"{winner!r}",
                flush=True,
            )
            if process.stdout:
                print(process.stdout[-2000:], flush=True)
            if process.stderr:
                print(process.stderr[-2000:], flush=True)

        return {
            "game": game_number,
            "bridge_starting_colour": bridge_starting_colour,
            "winner": winner,
            "status": status,
            "return_code": process.returncode,
        }
    finally:
        if game_log.exists():
            game_log.unlink()


def is_failed_load(status):
    # Game.py writes the enum name in the winner log.
    return status.strip().upper() == "FAILED_LOAD"


def main():
    parser = argparse.ArgumentParser(
        description=f"Run Bridge MCTS {POSITION_LABEL} against baseline MCTS."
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

    bridge_wins = 0
    base_wins = 0
    failed_loads = 0
    unknown_results = 0
    bridge_wins_as_starting_red = 0
    bridge_wins_as_starting_blue = 0
    start = time.monotonic()

    print("=" * 70)
    print(f"BRIDGE MCTS ({POSITION_LABEL}) vs BASELINE MCTS")
    print("=" * 70)
    print(f"Games: {args.games}")
    print(f"Bridge always starts as: {'RED' if BRIDGE_IS_PLAYER1 else 'BLUE'}")
    print("No --seed argument is passed; agents use their own random seeding.")
    print(f"CSV results: {RESULTS_FILE}")
    print("=" * 70, flush=True)

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        csv_file.flush()

        for game_number in range(1, args.games + 1):
            result = run_game(game_number)
            writer.writerow(result)
            csv_file.flush()

            winner = result["winner"]
            status = result["status"]

            # A failed agent load is not evidence of playing strength.
            if is_failed_load(status):
                failed_loads += 1
                outcome_label = "FAILED LOAD"
            elif winner == "BRIDGE":
                bridge_wins += 1
                outcome_label = "BRIDGE"
                if result["bridge_starting_colour"] == "RED":
                    bridge_wins_as_starting_red += 1
                else:
                    bridge_wins_as_starting_blue += 1
            elif winner == "BASE":
                base_wins += 1
                outcome_label = "BASE"
            else:
                unknown_results += 1
                outcome_label = "UNKNOWN"

            elapsed = format_time(time.monotonic() - start)
            decisive = bridge_wins + base_wins
            rate = bridge_wins / decisive * 100 if decisive else 0.0
            print(
                f"Game {game_number:03d}/{args.games} | "
                f"Winner: {outcome_label:<11} | "
                f"Bridge {bridge_wins} - {base_wins} Base | "
                f"Failed loads: {failed_loads} | "
                f"Bridge win rate: {rate:.1f}% | "
                f"Elapsed: {elapsed}",
                flush=True,
            )

    decisive_games = bridge_wins + base_wins
    bridge_win_rate = bridge_wins / decisive_games * 100 if decisive_games else 0.0

    print("\\n" + "=" * 70)
    print("EXPERIMENT FINISHED")
    print("=" * 70)
    print(f"Games attempted: {args.games}")
    print(f"Bridge wins: {bridge_wins}")
    print(f"Base wins: {base_wins}")
    print(f"Failed-load games (excluded from win rate): {failed_loads}")
    print(f"Unknown/unreadable results: {unknown_results}")
    print(f"Bridge win rate (decisive, non-load-failure games): {bridge_win_rate:.2f}%")
    print(f"Total time: {format_time(time.monotonic() - start)}")
    print(f"Results saved to: {RESULTS_FILE}")
    print("=" * 70)


if __name__ == "__main__":
    main()
