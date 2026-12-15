"""Split by fight date and prepare numeric inputs using training data."""

from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent / "cleaned"
fights = pd.read_csv(folder / "matchup_features.csv", parse_dates=["Event_Date"])
fights = fights.sort_values(["Event_Date", "Fight_URL"]).reset_index(drop=True)
if fights["Event_Date"].isna().any() or not fights["Fight_URL"].is_unique:
    raise ValueError("Each matchup needs a date and a unique fight ID.")

# Pick the end of the day closest to each target row count.
day_ends = fights.groupby("Event_Date").size().cumsum()
train_end = day_ends.loc[(day_ends - len(fights) * 0.70).abs().idxmin()]
valid_end = day_ends.loc[(day_ends - len(fights) * 0.85).abs().idxmin()]
train = fights.iloc[:train_end]
validation = fights.iloc[train_end:valid_end]
test = fights.iloc[valid_end:]
train_before_validation = train.Event_Date.max() < validation.Event_Date.min()
validation_before_test = validation.Event_Date.max() < test.Event_Date.min()
if not (train_before_validation and validation_before_test):
    raise ValueError("The splits need separate, consecutive date ranges.")

stats = [
    "Age_Years",
    "Previous_Wins",
    "Previous_Losses",
    "Sig_Strikes_Per_Min",
    "Takedowns_Per_15_Min",
]
numeric = ["F" + str(side) + "_" + stat for side in [1, 2] for stat in stats]
numeric += [stat + "_Diff" for stat in stats]

medians = train[numeric].median()
if medians.isna().any():
    raise ValueError("A numeric feature has no observed training values.")
filled_train = train[numeric].fillna(medians)
means = filled_train.mean()
scales = filled_train.std(ddof=0).replace(0, 1)
weight_classes = sorted(train["Weight_Class"].dropna().unique())

output = folder / "splits"
output.mkdir(exist_ok=True)
for name, rows in [("train", train), ("validation", validation), ("test", test)]:
    inputs = (rows[numeric].fillna(medians) - means) / scales
    # A new or unknown weight class has zeros in all training class columns.
    classes = pd.get_dummies(rows["Weight_Class"], dtype=int)
    classes = classes.reindex(columns=weight_classes, fill_value=0)
    inputs = pd.concat([inputs, classes.add_prefix("Weight_Class_")], axis=1)
    inputs.to_csv(output / (name + "_X.csv"), index=False)
    rows[["Fighter_1_Won"]].to_csv(output / (name + "_y.csv"), index=False)
    rows[["Fight_URL", "Event_Date", "Fighter_1", "Fighter_2"]].to_csv(
        output / (name + "_fights.csv"), index=False
    )
    print(
        name, len(rows), "fights,", rows.Event_Date.min().date(), "to", rows.Event_Date.max().date()
    )
