"""Generate and play a crossword based on one day's news.

Set GROQ_API_KEY in the environment or the project's .env file.
"""

import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import sys

from creator import (
    collect_news, create_puzzle, groq_error_body, learn_from_plays, target_distance,
    validate_profile, validate_puzzle, write_json,
)
from player import play_puzzle, puzzle_news


PROJECT_DIR = Path(__file__).resolve().parent
MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
TRAINING_ROUNDS = 5


def api_key():
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    env_file = PROJECT_DIR / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "GROQ_API_KEY":
                value = value.split("#", 1)[0].strip().strip("\"'")
                if value:
                    return value
    raise ValueError("Set GROQ_API_KEY in the environment or in the project's .env file.")


def training_log(path, dates, model):
    config = {"version": 1, "model": model, "news_dates": [day.isoformat() for day in dates]}
    if not path.exists():
        return config | {"profile": {}, "rounds": [], "pending_puzzle": None}
    log = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(log, dict) or any(log.get(key) != value for key, value in config.items()):
        raise ValueError(f"{path} belongs to another run. Use --output for a new log.")
    rounds = log.get("rounds")
    if not isinstance(rounds, list) or len(rounds) > TRAINING_ROUNDS:
        raise ValueError(f"Invalid round history in {path}.")
    profile = {}
    for round_number, entry in enumerate(rounds, 1):
        if not isinstance(entry, dict) or entry.get("round") != round_number or entry.get("profile_before") != profile:
            raise ValueError(f"Invalid round {round_number} in {path}.")
        puzzle = entry.get("puzzle")
        validate_puzzle(puzzle)
        if puzzle["news_date"] != config["news_dates"][round_number - 1]:
            raise ValueError(f"Round {round_number} has an unexpected news date in {path}.")
        profile, _ = learn_from_plays(profile, puzzle)
        if entry.get("profile_after") != profile:
            raise ValueError(f"Round {round_number} has an unexpected profile in {path}.")
    if validate_profile(log.get("profile")) != profile:
        raise ValueError(f"The profile does not match completed rounds in {path}.")
    pending = log.get("pending_puzzle")
    if pending is not None:
        validate_puzzle(pending, allow_partial_plays=True)
        if len(rounds) == TRAINING_ROUNDS or pending["news_date"] != config["news_dates"][len(rounds)]:
            raise ValueError(f"The pending puzzle has an unexpected news date in {path}.")
    return log


def train(client, model, dates, cache_dir, output):
    """Train on five different dates, keeping the history and learned profile in one JSON file."""
    if len(dates) != TRAINING_ROUNDS or len(set(dates)) != TRAINING_ROUNDS:
        raise ValueError("Training requires exactly five distinct news dates.")
    log = training_log(output, dates, model)
    completed = len(log["rounds"])
    if completed:
        print(f"Loaded {completed}/{TRAINING_ROUNDS} completed rounds from {output}.", file=sys.stderr)
    for index in range(completed, TRAINING_ROUNDS):
        news_date = dates[index]
        round_number = index + 1
        profile = log["profile"]
        print(f"Round {round_number}/{TRAINING_ROUNDS}, news from {news_date}.", file=sys.stderr)
        puzzle = log.get("pending_puzzle")
        if puzzle is None:
            articles = collect_news(news_date, [], cache_dir)
            puzzle = create_puzzle(client, model, articles, news_date, f"training-{round_number}", profile=profile)
            log["pending_puzzle"] = puzzle
            write_json(output, log)
        def checkpoint(partial):
            log["pending_puzzle"] = partial
            write_json(output, log)

        played = play_puzzle(
            client, model, puzzle, puzzle_news(puzzle, cache_dir),
            prior_plays=puzzle["plays"], checkpoint=checkpoint,
        )
        scores = {play["persona"]: play["words_solved"] for play in played["plays"]}
        updated, change = learn_from_plays(profile, played)
        distances = [target_distance(score) for score in scores.values()]
        log["rounds"].append({
            "round": round_number, "news_date": news_date.isoformat(), "scores": scores,
            "personas_on_target": distances.count(0), "total_distance_from_target": sum(distances),
            "profile_before": profile, "change": change, "profile_after": updated, "puzzle": played,
        })
        log["profile"] = updated
        log["pending_puzzle"] = None
        write_json(output, log)
        print(f"Round {round_number}: {change['reason']}", file=sys.stderr)
    return log


def read_learned_profile(path):
    log = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(log, dict) or not isinstance(log.get("rounds"), list) or len(log["rounds"]) != TRAINING_ROUNDS:
        raise ValueError("--profile requires a completed five-round training log.")
    return validate_profile(log.get("profile"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache-dir", type=Path, default=PROJECT_DIR / ".news-cache")
    common.add_argument("--output", type=Path)
    common.add_argument("--model", choices=MODELS, default=MODELS[0])
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", parents=[common], help="Create a crossword draft from news.")
    generate.add_argument("news_date", type=date.fromisoformat, metavar="YYYY-MM-DD")
    generate.add_argument("--article", action="append", default=[], help="Use this article URL. May be repeated.")
    generate.add_argument("--puzzle-id", help="Defaults to draft-YYYY-MM-DD.")
    generate.add_argument("--profile", type=Path, help="Use the learned settings from a completed training log.")
    play = commands.add_parser("play", parents=[common], help="Run all three player personas on a crossword.")
    play.add_argument("puzzle", type=Path, help="Puzzle JSON. Updated in place unless --output is given.")
    training = commands.add_parser("train", parents=[common], help="Run five automatic learning rounds on different dates.")
    training.add_argument("dates", type=date.fromisoformat, nargs=TRAINING_ROUNDS, metavar="YYYY-MM-DD")
    argv = sys.argv[1:]
    if argv and re.fullmatch(r"\d{4}-\d{2}-\d{2}", argv[0]):
        argv = ["generate", *argv]
    args = parser.parse_args(argv)
    if args.command == "train" and len(set(args.dates)) != TRAINING_ROUNDS:
        training.error("Provide five distinct news dates.")
    try:
        from groq import APIError, Groq
    except ImportError:
        parser.exit(1, "Install the dependencies with python -m pip install -r requirement.txt.\n")
    try:
        key = api_key()
        with Groq(api_key=key, timeout=60.0, max_retries=1) as client:
            if args.command == "train":
                output = args.output or Path("improvement-log.json")
                train(client, args.model, args.dates, args.cache_dir, output)
                print(f"Five rounds recorded in {output}.")
                return
            if args.command == "play":
                puzzle = json.loads(args.puzzle.read_text(encoding="utf-8"))
                validate_puzzle(puzzle, draft=True)
                articles = puzzle_news(puzzle, args.cache_dir)
                puzzle = play_puzzle(client, args.model, puzzle, articles)
                output = args.output or args.puzzle
            else:
                articles = collect_news(args.news_date, args.article, args.cache_dir)
                print(f"Loaded {len(articles)} articles for {args.news_date}.", file=sys.stderr)
                puzzle_id = args.puzzle_id or f"draft-{args.news_date}"
                profile = read_learned_profile(args.profile) if args.profile else None
                puzzle = create_puzzle(client, args.model, articles, args.news_date, puzzle_id, profile=profile)
                output = args.output or Path(f"puzzle-{args.news_date}.json")
        write_json(output, puzzle)
    except APIError as error:
        status = getattr(error, "status_code", None)
        detail = f"HTTP {status}" if status else type(error).__name__
        code = groq_error_body(error).get("code")
        if isinstance(code, str) and re.fullmatch(r"[a-z0-9_]{1,60}", code):
            detail += f", {code}"
        parser.exit(1, f"Groq request failed ({detail}).\n")
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if args.command == "play":
        print(f"Wrote crossword with persona play logs to {output}.")
    else:
        print(f"Wrote crossword draft to {output} (persona plays are pending).")


if __name__ == "__main__":
    main()
