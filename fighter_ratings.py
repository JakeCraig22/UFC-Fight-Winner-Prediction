"""Calculate pre-fight Elo ratings from earlier fight dates."""

from collections import defaultdict
from pathlib import Path

import pandas as pd
folder = Path(__file__).resolve().parent / "cleaned"
results = folder / "results"
results.mkdir(exist_ok=True)
fights = pd.read_csv(folder / "fights.csv", parse_dates=["Event_Date"])
profiles = pd.read_csv(folder / "fighters.csv")
shared_names = set(profiles.loc[profiles.Fighter_Name.duplicated(False), "Fighter_Name"])
ratings = defaultdict(lambda: 1500.0)
minutes = defaultdict(float)
strike_margin = defaultdict(int)
history = []

for date, bouts in fights.groupby("Event_Date", sort=True):
    # Save everyone's pre-fight values before updating anyone on this date.
    changes = defaultdict(float)
    for bout in bouts.itertuples():
        first, second = sorted([bout.Fighter_1, bout.Fighter_2])
        if first in shared_names or second in shared_names:
            history.append([bout.Fight_URL, None, None])
            continue
        gap = ratings[first] - ratings[second]
        margin = None
        if minutes[first] > 0 and minutes[second] > 0:
            margin = strike_margin[first] / minutes[first] - strike_margin[second] / minutes[second]
        history.append([bout.Fight_URL, gap, margin])
        if bout.Winner in (first, second):
            expected = 1 / (1 + 10 ** (-gap / 400))
            change = 32 * (int(bout.Winner == first) - expected)
            changes[first] += change
            changes[second] -= change
    for name, change in changes.items():
        ratings[name] += change
    for bout in bouts.itertuples():
        net = bout.F1_Sig_Landed - bout.F2_Sig_Landed
        for name, landed in [(bout.Fighter_1, net), (bout.Fighter_2, -net)]:
            if name not in shared_names:
                minutes[name] += bout.Total_Fight_Time_Sec / 60
                strike_margin[name] += landed

data = pd.read_csv(folder / "matchup_features.csv").set_index("Fight_URL")
extra = pd.DataFrame(
    history, columns=["Fight_URL", "Rating gap", "Strike margin gap"]
)
data = data.join(extra.set_index("Fight_URL"), validate="one_to_one")
data["Experience gap"] = data.Previous_Wins_Diff + data.Previous_Losses_Diff
features = ["Rating gap", "Strike margin gap", "Age_Years_Diff", "Experience gap"]


def get_split(name):
    ids = pd.read_csv(folder / "splits" / (name + "_fights.csv"))["Fight_URL"]
    return data.loc[ids]
