"""Find opponent changes in archived UFC event calendars."""

import os
import re
import subprocess
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def simple_name(name):
    text = unicodedata.normalize("NFKD", name.casefold())
    return re.sub("[^a-z0-9]", "", text)


def parse_opponents(block):
    pairs = {}
    for entry in block.split(r"\n"):
        entry = re.sub(r"\s*\([^)]*\)", "", entry)
        match = re.search(r"•\s*(.+?)\s+vs\.?\s+(.+?)\s+@", entry)
        if match:
            first, second = [simple_name(part) for part in match.groups()]
            pairs[first] = second
            pairs[second] = first
    return pairs


def replacements():
    repo = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ufc-cal-history.git"
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--bare",
                "--single-branch",
                "--branch",
                "ics",
                "https://github.com/clarencechaan/ufc-cal.git",
                str(repo),
            ],
            check=True,
        )
    git = ["git", "--git-dir=" + str(repo)]
    tip = "297edfec9d6b8926960db6837a6c9b50a9577d4d"
    commits = subprocess.check_output(
        git + ["log", "--reverse", "--since=2023-09-01", "--format=%ct %H", tip, "--", "UFC.ics"],
        text=True,
    )
    previous = {}
    seen = set()
    found = []
    # Read the archived cards without checking out thousands of files.
    with subprocess.Popen(
        git + ["cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as reader:
        for line in commits.splitlines():
            timestamp, commit = line.split()
            observed = datetime.fromtimestamp(int(timestamp), timezone.utc).date()
            reader.stdin.write((commit + ":UFC.ics\n").encode())
            reader.stdin.flush()
            header = reader.stdout.readline().split()
            if header[-1] == b"missing":
                continue
            raw = reader.stdout.read(int(header[-1]))
            reader.stdout.read(1)
            text = re.sub(r"\r?\n[ \t]", "", raw.decode("utf8", errors="replace"))
            for block in text.split("BEGIN:VEVENT")[1:]:
                event_id = re.search(r"^UID:(.+)", block, re.M)
                start = re.search(r"^DTSTART:(\d{8})", block, re.M)
                if not event_id or not start:
                    continue
                event = event_id[1].strip()
                date = datetime.strptime(start[1], "%Y%m%d").date()
                if not 0 < (date - observed).days <= 100:
                    continue
                pairs = parse_opponents(block)
                if not pairs:
                    continue
                if event in previous:
                    old_day, old = previous[event]
                    for returning_fighter, replacement in pairs.items():
                        former_opponent = old.get(returning_fighter)
                        if (
                            former_opponent
                            and former_opponent != replacement
                            and replacement not in old
                            and former_opponent not in pairs
                            and (event, returning_fighter, replacement) not in seen
                            and (observed - old_day).days <= 7
                        ):
                            found.append(
                                [
                                    date,
                                    observed,
                                    returning_fighter,
                                    replacement,
                                    former_opponent,
                                    commit,
                                ]
                            )
                previous[event] = observed, pairs
                seen.update((event, first, second) for first, second in pairs.items())
        reader.stdin.close()
    return pd.DataFrame(
        found, columns=["Event UTC", "Observed", "Incumbent", "Replacement", "Departed", "Commit"]
    )
