#!/usr/bin/env python3
"""Build MCTSFull, benchmark it, and append an experiment history.

From the repository root:
    python3 -u agents/Group023/full_test.py --build-opponents --seed 42
    python3 -u agents/Group023/full_test.py --games 20 --seed 42
    python3 -u agents/Group023/full_test.py rave --games 20 --seed 42

By default, 100 games per opponent, alternating starting colours.
Requires g++ (C++17). Run only one benchmark at a time in a checkout.
"""
import argparse
import csv
import hashlib
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[1]
HEX_SCRIPT = REPOSITORY_ROOT / "Hex.py"
CPP_DIR = SCRIPT_DIR / "cpp"
HISTORY = SCRIPT_DIR / "full_test_history.csv"
DETAILS = SCRIPT_DIR / "full_test_games.csv"
AGENT_MODULE = "agents.Group023.TestAgent"
MCTS_FULL_CLASS = "MCTSFull"
MCTS_FULL_NAME = "MCTS_full"
OPPONENTS = {
    "base": ("MCTSBase", "base", "MCTSBase.cpp"),
    "bridge": ("MCTSBridge", "bridge", "MCTS_bridge.cpp"),
    "rave": ("MCTSRave", "rave", "MCTS_rave.cpp"),
    "shortpath": ("MCTSShortPath", "shortpath", "MCTS_shortpath.cpp"),
}
TOTAL_GAMES = 100
PROCESS_TIMEOUT_SECONDS = 660

# Fail rather than silently omit a renamed or nonliteral parameter.
WEIGHT_FIELDS = [
    "EXPLORATION", "PRIOR_WEIGHT", "BRIDGE_BIAS", "RAVE_BIAS_DEFAULT",
    "BRIDGE_PRESERVE", "BRIDGE_COMPLETE", "OP_BRIDGE_AVOID", "OP_BRIDGE_BLOCK",
    "ATTACK_WEIGHT", "DEFENCE_WEIGHT", "MOBILITY_WEIGHT", "RESISTANCE_WEIGHT",
    "TWO_WEIGHT", "WIDENING_CONSTANT", "DEEP_WIDENING", "DEEP_LEVELS",
    "ROLLOUT_PLIES", "ROLLOUT_SAMPLE", "FRIENDLY_CONDUCTIVITY",
    "EMPTY_CONDUCTIVITY", "IMMEDIATE_WIN_SCORE", "IMMEDIATE_BLOCK_SCORE",
]
CSV_FIELDS = [
    "game", "opponent", "mcts_full_colour", "winner", "mcts_full_result",
    "status", "seed", "return_code",
]
DETAIL_FIELDS = ["run_id", "elapsed_seconds"] + CSV_FIELDS
METRICS = [
    "attempted", "wins", "losses", "win_rate_pct", "normal_games",
    "normal_win_rate_pct", "red_games", "red_win_rate_pct", "blue_games",
    "blue_win_rate_pct", "abnormal_decisions", "no_result", "elapsed_seconds",
]
HISTORY_FIELDS = [
    "run_id", "started_utc", "run_status", "opponents", "games_per_opponent",
    "starting_seed", "simulations", "full_source_sha256", "full_binary_sha256",
] + WEIGHT_FIELDS + ["RAVE_BIAS_EFFECTIVE"] + [
    f"{key}_binary_sha256" for key in OPPONENTS
] + [f"{key}_{metric}" for key in OPPONENTS for metric in METRICS] + [
    "overall_win_rate_pct", "overall_normal_win_rate_pct", "elapsed_seconds",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opponent", nargs="?", default="all",
                        choices=["all", *OPPONENTS],
                        help="Default: all four opponents.")
    parser.add_argument("--games", type=int, default=TOTAL_GAMES,
                        help="Games PER opponent; must be positive and even.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Starting game seed (random if omitted).")
    parser.add_argument("--build-opponents", action="store_true",
                        help="Also rebuild selected opponents; use on first run.")
    args = parser.parse_args()
    if args.games <= 0 or args.games % 2:
        parser.error("--games must be positive and even (balanced starting colours).")
    max_seed = 2**31 - 1 - (args.games - 1)
    if max_seed < 0 or (args.seed is not None and not 0 <= args.seed <= max_seed):
        parser.error(f"--seed must be between 0 and {max_seed} for this game count.")
    if args.seed is None:
        args.seed = random.SystemRandom().randint(0, max_seed)
    return args


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_configuration():
    source = (CPP_DIR / "MCTS_full.cpp").read_text(encoding="utf-8")
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    weights = {}
    for name in WEIGHT_FIELDS:
        matches = re.findall(rf"\bconstexpr\s+(?:double|int)\s+{name}\s*=\s*({number})\s*;", source)
        if len(matches) != 1:
            raise ValueError(f"Expected one numeric constexpr for {name} in MCTS_full.cpp")
        weights[name] = matches[0]
    main = (CPP_DIR / "main.cpp").read_text(encoding="utf-8")
    match = re.search(r"\bMCTS\s+agent\s*\(\s*(\d+)\s*,", main)
    if not match:
        raise ValueError("Cannot read simulation count from main.cpp")
    weights["simulations"] = int(match.group(1))
    weights["RAVE_BIAS_EFFECTIVE"] = weights["RAVE_BIAS_DEFAULT"]
    return weights


def build(source, binary):
    command = ["g++", "-std=c++17", "-O3", "HexBoard.cpp", "Heuristics.cpp",
               source, "main.cpp", "-o", binary]
    print("Building:", " ".join(command), flush=True)
    subprocess.run(command, cwd=CPP_DIR, check=True)


def check_csv(path, fields):
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as file:
            if next(csv.reader(file), None) != fields:
                raise ValueError(f"Unexpected CSV header in {path}; move it aside before running.")


def append_csv(path, fields, row):
    # A single writer per checkout is assumed. Preserve existing experiments.
    check_csv(path, fields)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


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
    # Blank is different from a genuine 0% win rate.
    return round(100 * wins / games, 2) if games else ""


def metrics(rows):
    decided = [r for r in rows if r["mcts_full_result"] in ("WIN", "LOSS")]
    normal = [r for r in decided if r["status"] == "WIN"]
    red = [r for r in decided if r["mcts_full_colour"] == "RED"]
    blue = [r for r in decided if r["mcts_full_colour"] == "BLUE"]
    def wins(group):
        return sum(r["mcts_full_result"] == "WIN" for r in group)
    return {
        "attempted": len(rows), "wins": wins(decided),
        "losses": len(decided) - wins(decided),
        "win_rate_pct": percentage(wins(decided), len(decided)),
        "normal_games": len(normal),
        "normal_win_rate_pct": percentage(wins(normal), len(normal)),
        "red_games": len(red), "red_win_rate_pct": percentage(wins(red), len(red)),
        "blue_games": len(blue), "blue_win_rate_pct": percentage(wins(blue), len(blue)),
        "abnormal_decisions": len(decided) - len(normal),
        "no_result": len(rows) - len(decided),
        "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in rows), 2),
    }


def main():
    args = parse_args()
    if not HEX_SCRIPT.is_file():
        raise FileNotFoundError(f"Could not find {HEX_SCRIPT}; put this script in agents/Group023.")
    # Both full and standalone RAVE read this environment variable. Reject it
    # to keep opponents fixed and make the recorded source weights authoritative.
    if "RAVE_BIAS" in os.environ:
        raise SystemExit("Unset RAVE_BIAS first (unset RAVE_BIAS); edit RAVE_BIAS_DEFAULT in MCTS_full.cpp instead.")
    check_csv(HISTORY, HISTORY_FIELDS)
    check_csv(DETAILS, DETAIL_FIELDS)
    selected = list(OPPONENTS) if args.opponent == "all" else [args.opponent]
    source = CPP_DIR / "MCTS_full.cpp"
    source_hash = sha256(source)
    configuration = read_configuration()
    build("MCTS_full.cpp", "hex_full")
    if sha256(source) != source_hash:
        raise RuntimeError("MCTS_full.cpp changed while building; rerun the experiment.")
    if args.build_opponents:
        for key in selected:
            build(OPPONENTS[key][2], f"hex_{key}")
    for key in selected:
        binary = CPP_DIR / f"hex_{key}"
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise SystemExit(f"Missing/nonexecutable {binary}. Rerun with --build-opponents.")

    run_id = uuid.uuid4().hex
    summary = {
        "run_id": run_id,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_status": "complete", "opponents": ";".join(selected),
        "games_per_opponent": args.games, "starting_seed": args.seed,
        "full_source_sha256": source_hash,
        "full_binary_sha256": sha256(CPP_DIR / "hex_full"),
        **configuration,
        **{f"{key}_binary_sha256": sha256(CPP_DIR / f"hex_{key}") for key in selected},
    }
    print(f"\nRun {run_id}: {args.games} games per opponent, {args.games * len(selected)} total; seed {args.seed}")
    print(f"{args.games // 2} games per starting colour per opponent.")
    for name, value in configuration.items():
        print(f"  {name} = {value}")
    rows_by_opponent = {key: [] for key in selected}
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="full_test_") as tmp:
            for key in selected:
                opponent_class, opponent_name, _ = OPPONENTS[key]
                rows = rows_by_opponent[key]
                print(f"\n=== MCTS_full vs {key} ===", flush=True)
                for game in range(1, args.games + 1):
                    colour = "RED" if game % 2 else "BLUE"
                    seed = args.seed + game - 1
                    game_start = time.monotonic()
                    print(f"{key}: game {game}/{args.games} ({colour}, seed {seed})", flush=True)
                    row = run_game(game, key, opponent_class, opponent_name, colour,
                                   seed, Path(tmp) / f"{key}_{game}.log")
                    row.update(run_id=run_id, elapsed_seconds=round(time.monotonic() - game_start, 3))
                    append_csv(DETAILS, DETAIL_FIELDS, row)
                    rows.append(row)
                    m = metrics(rows)
                    print(f"  {row['mcts_full_result']} ({row['status']}); "
                          f"{m['wins']}W/{m['losses']}L, rate={m['win_rate_pct']}%, "
                          f"no result={m['no_result']}", flush=True)
    except KeyboardInterrupt:
        summary["run_status"] = "interrupted"
        print("\nInterrupted; saving completed games and partial summary.", flush=True)
    except Exception:
        summary["run_status"] = "error"
        raise
    finally:
        all_rows = []
        print("\n=== EXPERIMENT SUMMARY ===")
        for key, rows in rows_by_opponent.items():
            all_rows.extend(rows)
            m = metrics(rows)
            summary.update({f"{key}_{name}": value for name, value in m.items()})
            print(f"{key:10s} {m['wins']}W/{m['losses']}L, "
                  f"win rate={m['win_rate_pct']}%, normal-only={m['normal_win_rate_pct']}%, "
                  f"attempted={m['attempted']}/{args.games}, no result={m['no_result']}")
        overall = metrics(all_rows)
        summary["overall_win_rate_pct"] = overall["win_rate_pct"]
        summary["overall_normal_win_rate_pct"] = overall["normal_win_rate_pct"]
        summary["elapsed_seconds"] = round(time.monotonic() - start, 2)
        if summary["run_status"] == "complete" and (overall["no_result"] or overall["abnormal_decisions"]):
            summary["run_status"] = "complete_with_abnormal_results"
        append_csv(HISTORY, HISTORY_FIELDS, summary)
        print(f"History: {HISTORY}\nPer-game details: {DETAILS}")
    return 130 if summary["run_status"] == "interrupted" else 0


if __name__ == "__main__":
    sys.exit(main())
