"""Train the final model and save the presentation results."""

import os
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from card_replacements import replacements, simple_name
from closing_odds import data, fresh, future
from fighter_ratings import get_split, results
from opening_odds import ids, stats
from matchup_model import fit_matchup_model

revision = "ec77f53737829c51fbf15ba140b46d36dee65d22"
cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "jds-mma" / revision


def load_csv(path):
    target = cache / path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/ehan03/jds-mma-data/" + revision + "/data/clean/"
        urlretrieve(url + quote(path), target)
    return pd.read_csv(target)


fighter_mapping = load_csv("fighter_mapping.csv").set_index("ufcstats_id")
fight_mapping = load_csv("bout_mapping.csv").set_index("ufcstats_id")
notices = load_csv("Bet MMA/late_replacements.csv").drop_duplicates()
misses = load_csv("Bet MMA/missed_weights.csv").drop_duplicates()
names = future.groupby("fight_id", sort=False).name.agg(list)
later = fresh.set_index("Fight").copy()
later["Event_Date"] = later.Date
for i in [1, 2]:
    later["Fighter_" + str(i)] = later.index.map(names.str[i - 1])
rows = pd.concat([data, later])
dates = pd.to_datetime(rows.Event_Date)
bout = rows.index.to_series().astype(str).str.split("/").str[-1].map(fight_mapping.betmma_id)
changes = replacements()
changes = changes.rename(columns={"Event UTC": "Event"})
archive = {}
for change in changes.itertuples():
    for offset in [0, 1]:
        event = pd.Timestamp(change.Event) - pd.Timedelta(days=offset)
        days = (event - pd.Timestamp(change.Observed)).days
        if 1 <= days <= 14:
            archive[(event, change.Replacement, change.Incumbent)] = days

for side, other in [("1", "2"), ("2", "1")]:
    name = rows["Fighter_" + side]
    profile = name.map(ids)
    fighter = profile.map(fighter_mapping.betmma_id)
    keys = pd.MultiIndex.from_arrays([bout, fighter])
    notice = (
        notices.groupby(["bout_id", "fighter_id"]).notice_time_days.min().reindex(keys).to_numpy()
    )
    card_days = [
        archive.get(key, np.nan)
        for key in zip(dates, name.map(simple_name), rows["Fighter_" + other].map(simple_name))
    ]
    days = np.where(np.isnan(notice), card_days, notice)
    rows["Short " + side] = ((days >= 1) & (days <= 14)).astype(float)
    rows["Miss " + side] = keys.isin(misses.set_index(["bout_id", "fighter_id"]).index).astype(
        float
    )
rows["Notice gap"] = rows["Short 1"] - rows["Short 2"]
rows["Weigh-in gap"] = rows["Miss 1"] - rows["Miss 2"]
columns = stats + ["Late log odds", "Notice gap", "Weigh-in gap"]
training = rows.loc[get_split("train").index]
model = fit_matchup_model(training, columns)
report = []
confidence = []

for period in ["validation", "test", "Later 2026"]:
    fight_ids = later.index if period == "Later 2026" else get_split(period).index
    evaluation = rows.loc[fight_ids]
    assert training.Event_Date.max() < evaluation.Event_Date.min()
    probability = model.predict_proba(evaluation[columns].fillna(0))[:, 1]
    picks = probability > 0.5
    actual = evaluation.Fighter_1_Won
    correct = picks == actual
    report.append([period, len(actual), correct.sum(), correct.mean()])
    high = np.maximum(probability, 1 - probability) >= 0.75
    for label, mask in [("At least 75%", high), ("Below 75%", ~high)]:
        confidence.append([period, label, mask.sum(), correct[mask].sum(), correct[mask].mean()])
    if period == "test":
        counts = confusion_matrix(actual, picks, labels=[0, 1]).ravel()
        matrix = pd.DataFrame([counts], columns=["TN", "FP", "FN", "TP"])
        matrix["Model"] = "Latest model"
        matrix.to_csv(results / "latest_confusion.csv", index=False)

summary = pd.DataFrame(report, columns=["Period", "Fights", "Correct", "Accuracy"])
summary.to_csv(results / "latest_scores.csv", index=False)
bands = pd.DataFrame(confidence, columns=["Period", "Confidence", "Fights", "Correct", "Accuracy"])
bands.to_csv(results / "latest_confidence.csv", index=False)
print(summary.to_string(index=False))
