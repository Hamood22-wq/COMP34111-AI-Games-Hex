#!/usr/bin/env python3
"""
Run 100 Hex games between MCTSFull and a selected Group023 opponent.

Run from the repository root:
    python3 agents/Group023/full_test.py bridge
    python3 agents/Group023/full_test.py base
    python3 agents/Group023/full_test.py rave
    python3 agents/Group023/full_test.py shortpath

MCTSFull plays 50 games as Red and 50 as Blue. The colour assignment
alternates between games. Results are written to a separate CSV per opponent.
"""

import argparse
import csv
import random
import subprocess
import sys
import tempfile
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[1]
HEX_SCRIPT = REPOSITORY_ROOT / "Hex.py"

AGENT_MODULE = "agents.Group023.TestAgent"
MCTS_FULL_CLASS = "MCTSFull"
MCTS_FULL_NAME = "MCTS_full"

OPPONENTS = {
    "base": ("MCTSBase", "base"),
    "bridge": ("MCTSBridge", "bridge"),
    "rave": ("MCTSRave", "rave"),
    "shortpath": ("MCTSShortPath", "shortpath"),
}

TOTAL_GAMES = 100

# Each player has a five-minute game-time allowance in Game.py. This
# additional process timeout allows for both players plus startup overhead.
PROCESS_TIMEOUT_SECONDS = 660

CSV_FIELDS = [
    "game",
    "opponent",
    "mcts_full_colour",
    "winner",
    "mcts_full_result",
    "status",
    "seed",
    "return_code",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run 100 games of MCTSFull against base, bridge, rave or shortpath."
        )
    )
    parser.add_argument(
        "opponent",
        choices=sorted(OPPONENTS),
        help="Opponent to play against: base, bridge, rave or shortpath.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Starting game seed. If omitted, a random starting seed is chosen.",
    )
    return parser.parse_args()


def read_game_result(log_path):
    """
    Read the final 'winner,<name>,<status>' record written by Game.py.

    Returns (winner, status), or (None, None) if no result record exists.
    """
    if not log_path.is_file():
        return None, None

    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None, None

    for line in reversed(lines):
        if line.startswith("winner,"):
            try:
                fields = next(csv.reader([line]))
            except (csv.Error, StopIteration):
                return None, None

            if len(fields) >= 3:
                return fields[1].strip(), fields[2].strip()

    return None, None


def run_game(
    game_number,
    opponent_key,
    opponent_class,
    opponent_name,
    mcts_colour,
    seed,
    log_path,
):
    """Run one game through the project's existing Hex.py runner."""

    opponent_colour = "BLUE" if mcts_colour == "RED" else "RED"

    mcts_spec = f"{AGENT_MODULE} {MCTS_FULL_CLASS}"
    opponent_spec = f"{AGENT_MODULE} {opponent_class}"

    if mcts_colour == "RED":
        red_spec = mcts_spec
        red_name = MCTS_FULL_NAME
        blue_spec = opponent_spec
        blue_name = opponent_name
    else:
        red_spec = opponent_spec
        red_name = opponent_name
        blue_spec = mcts_spec
        blue_name = MCTS_FULL_NAME

    command = [
        sys.executable,
        str(HEX_SCRIPT),
        "-p1", red_spec,
        "-p1Name", red_name,
        "-p2", blue_spec,
        "-p2Name", blue_name,
        "--seed", str(seed),
        "-l", str(log_path),
    ]

    try:
        completed = subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            timeout=PROCESS_TIMEOUT_SECONDS,
            check=False,
        )
        return_code = completed.returncode

    except subprocess.TimeoutExpired:
        return {
            "game": game_number,
            "opponent": opponent_key,
            "mcts_full_colour": mcts_colour,
            "winner": "",
            "mcts_full_result": "NO_RESULT",
            "status": "PROCESS_TIMEOUT",
            "seed": seed,
            "return_code": "",
        }

    winner, status = read_game_result(log_path)

    if winner is None or status is None:
        # Preserve useful diagnostics when Hex.py exits without writing
        # its normal final result record.
        diagnostic = ""
        if completed.stderr:
            diagnostic = completed.stderr.strip().splitlines()[-1]

        if completed.stdout:
            diagnostic = completed.stdout.strip().splitlines()[-1]

        if diagnostic:
            print(f"  No game result was recorded: {diagnostic}")

        return {
            "game": game_number,
            "opponent": opponent_key,
            "mcts_full_colour": mcts_colour,
            "winner": "",
            "mcts_full_result": "NO_RESULT",
            "status": "PROCESS_ERROR",
            "seed": seed,
            "return_code": return_code,
        }

    # FAILED_LOAD means the game did not actually take place, so it must
    # not be counted as a played win or loss.
    if status == "FAILED_LOAD":
        mcts_result = "NOT_PLAYED"
    elif winner == MCTS_FULL_NAME:
        mcts_result = "WIN"
    elif winner == opponent_name:
        mcts_result = "LOSS"
    else:
        mcts_result = "NO_RESULT"

    return {
        "game": game_number,
        "opponent": opponent_key,
        "mcts_full_colour": mcts_colour,
        "winner": winner,
        "mcts_full_result": mcts_result,
        "status": status,
        "seed": seed,
        "return_code": return_code,
    }


def percentage(wins, games):
    return wins / games * 100 if games else 0.0


def print_summary(rows, opponent_name, csv_path, starting_seed):
    played = [
        row for row in rows
        if row["mcts_full_result"] in ("WIN", "LOSS")
    ]

    wins = sum(row["mcts_full_result"] == "WIN" for row in played)
    losses = sum(row["mcts_full_result"] == "LOSS" for row in played)

    red_games = [
        row for row in played if row["mcts_full_colour"] == "RED"
    ]
    blue_games = [
        row for row in played if row["mcts_full_colour"] == "BLUE"
    ]

    red_wins = sum(row["mcts_full_result"] == "WIN" for row in red_games)
    blue_wins = sum(row["mcts_full_result"] == "WIN" for row in blue_games)

    not_played = sum(row["status"] == "FAILED_LOAD" for row in rows)
    no_result = sum(
        row["mcts_full_result"] == "NO_RESULT" for row in rows
    )

    print("\n" + "=" * 68)
    print(f"FINAL RESULTS: MCTS_full vs {opponent_name}")
    print("=" * 68)
    print(f"Games requested:          {TOTAL_GAMES}")
    print(f"Games with a result:       {len(played)}")
    print(f"MCTS_full wins:            {wins}")
    print(f"{opponent_name} wins:       {losses}")
    print(
        f"Overall MCTS_full win rate: {percentage(wins, len(played)):.2f}%"
        f" ({wins}/{len(played)})"
    )

    print("\nBY STARTING COLOUR")
    print("-" * 68)
    print(
        f"Red:  {percentage(red_wins, len(red_games)):.2f}% "
        f"({red_wins}/{len(red_games)})"
    )
    print(
        f"Blue: {percentage(blue_wins, len(blue_games)):.2f}% "
        f"({blue_wins}/{len(blue_games)})"
    )

    print("\nOTHER OUTCOMES")
    print("-" * 68)
    print(f"Failed to load (not counted as games): {not_played}")
    print(f"No result / process errors:            {no_result}")
    print(f"Starting seed:                         {starting_seed}")
    print(f"Results CSV:                            {csv_path}")
    print("=" * 68)


def main():
    args = parse_args()

    if not HEX_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Could not find Hex.py at {HEX_SCRIPT}. "
            "Run this script from within your project checkout."
        )

    opponent_class, opponent_name = OPPONENTS[args.opponent]

    # Leave room for all 100 game seeds while staying within Hex.py's
    # expected non-negative 32-bit seed range.
    if args.seed is None:
        starting_seed = random.SystemRandom().randint(
            0, (2**31) - TOTAL_GAMES - 1
        )
    else:
        starting_seed = args.seed
        if not 0 <= starting_seed <= (2**31) - TOTAL_GAMES - 1:
            raise ValueError(
                f"--seed must be between 0 and {(2**31) - TOTAL_GAMES - 1}."
            )

    csv_path = SCRIPT_DIR / f"full_test_{args.opponent}_results.csv"

    print("=" * 68)
    print(f"STARTING EXPERIMENT: MCTS_full vs {opponent_name}")
    print("=" * 68)
    print(f"Games: {TOTAL_GAMES}")
    print("MCTS_full: 50 as Red, 50 as Blue")
    print(f"Starting seed: {starting_seed}")
    print(f"Results will be saved to: {csv_path}")
    print("=" * 68)

    rows = []

    # Temporary per-game logs are used to read the authoritative result
    # line written by Game.py. They are removed after the experiment.
    with tempfile.TemporaryDirectory(prefix="full_test_") as log_dir:
        log_dir = Path(log_dir)

        with csv_path.open(
            "w", newline="", encoding="utf-8"
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            csv_file.flush()

            for game_number in range(1, TOTAL_GAMES + 1):
                # Alternating gives exactly 50 games in each starting colour.
                mcts_colour = "RED" if game_number % 2 == 1 else "BLUE"
                seed = starting_seed + game_number - 1
                log_path = log_dir / f"game_{game_number:03d}.log"

                print(
                    f"\nGame {game_number:3}/{TOTAL_GAMES}: "
                    f"MCTS_full as {mcts_colour}"
                )

                row = run_game(
                    game_number=game_number,
                    opponent_key=args.opponent,
                    opponent_class=opponent_class,
                    opponent_name=opponent_name,
                    mcts_colour=mcts_colour,
                    seed=seed,
                    log_path=log_path,
                )

                rows.append(row)
                writer.writerow(row)
                csv_file.flush()

                result = row["mcts_full_result"]
                status = row["status"]
                winner = row["winner"] or "unknown"

                print(
                    f"  Winner: {winner} | "
                    f"MCTS_full: {result} | "
                    f"Game status: {status} | "
                    f"Seed: {seed}"
                )

                # Running tally: count only games that produced a win or loss.
                decided_games = [
                    completed_row for completed_row in rows
                    if completed_row["mcts_full_result"] in ("WIN", "LOSS")
                ]
                running_wins = sum(
                    completed_row["mcts_full_result"] == "WIN"
                    for completed_row in decided_games
                )
                running_losses = sum(
                    completed_row["mcts_full_result"] == "LOSS"
                    for completed_row in decided_games
                )
                running_rate = percentage(running_wins, len(decided_games))

                print(
                    f"  RUNNING TALLY: {running_wins} wins - "
                    f"{running_losses} losses | "
                    f"Win rate: {running_rate:.2f}% "
                    f"({running_wins}/{len(decided_games)} decided games)",
                    flush=True,
                )

    print_summary(
        rows=rows,
        opponent_name=opponent_name,
        csv_path=csv_path,
        starting_seed=starting_seed,
    )


if __name__ == "__main__":
    main()
