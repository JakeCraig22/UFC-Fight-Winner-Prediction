"""Build each matchup from fighter history before its event date."""

from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent / "cleaned"
fights = pd.read_csv(folder / "fights.csv", parse_dates=["Event_Date"])
# A birth date is fixed. The profiles have no date for when height or reach
# was measured, so we can't place those measurements before a particular bout.
fighters = pd.read_csv(
    folder / "fighters.csv", usecols=["Fighter_Name", "DOB"], parse_dates=["DOB"]
)
matchup_columns = [
    "Fight_URL",
    "Event_Date",
    "Fighter_1",
    "Fighter_2",
    "Weight_Class",
    "Fighter_1_Won",
]
matchups = pd.read_csv(
    folder / "winner_model.csv", usecols=matchup_columns, parse_dates=["Event_Date"]
)

# The fight file gives us names. A shared name can't identify either fighter.
shared_names = fighters.loc[fighters["Fighter_Name"].duplicated(False), "Fighter_Name"]
profiles = fighters[~fighters["Fighter_Name"].isin(shared_names)]
profiles = profiles.set_index("Fighter_Name")

appearances = []
for side, opponent in [(1, 2), (2, 1)]:
    name = fights["Fighter_" + str(side)]
    appearances.append(
        pd.DataFrame(
            {
                "Name": name,
                "Event_Date": fights["Event_Date"],
                "Wins": fights["Winner"] == name,
                "Losses": fights["Winner"] == fights["Fighter_" + str(opponent)],
                "Sig_Strikes": fights["F" + str(side) + "_Sig_Landed"],
                "Takedowns": fights["F" + str(side) + "_TD_Landed"],
                "Seconds": fights["Total_Fight_Time_Sec"],
            }
        )
    )

# Tournament fighters sometimes fought twice in a day. Both bouts need the
# record the fighter brought into that day.
appearances = pd.concat(appearances, ignore_index=True)
daily = appearances.groupby(["Name", "Event_Date"], sort=True).sum()
totals = daily.groupby(level="Name").cumsum()
past_totals = totals.groupby(level="Name").shift(fill_value=0)
minutes = past_totals["Seconds"].where(past_totals["Seconds"] > 0) / 60

history = pd.DataFrame(
    {
        "Previous_Wins": past_totals["Wins"],
        "Previous_Losses": past_totals["Losses"],
        "Sig_Strikes_Per_Min": past_totals["Sig_Strikes"] / minutes,
        "Takedowns_Per_15_Min": 15 * past_totals["Takedowns"] / minutes,
    }
)
history = history.loc[~history.index.get_level_values("Name").isin(shared_names)]

for side in [1, 2]:
    name = "Fighter_" + str(side)
    prefix = "F" + str(side) + "_"
    matchups = matchups.join(profiles.add_prefix(prefix), on=name, validate="many_to_one")
    birth_dates = matchups.pop(prefix + "DOB")
    days_old = (matchups["Event_Date"] - birth_dates).dt.days
    matchups[prefix + "Age_Years"] = (days_old / 365.2425).round(3)
    matchups = matchups.join(
        history.add_prefix(prefix), on=[name, "Event_Date"], validate="many_to_one"
    )

for stat in ["Age_Years", *history.columns]:
    matchups[stat + "_Diff"] = matchups["F1_" + stat] - matchups["F2_" + stat]

matchups.to_csv(folder / "matchup_features.csv", index=False)
print("Matchups with features:", len(matchups))
ambiguous = matchups[["Fighter_1", "Fighter_2"]].isin(shared_names.tolist())
print("Fighter appearances with a shared name:", ambiguous.sum().sum())
