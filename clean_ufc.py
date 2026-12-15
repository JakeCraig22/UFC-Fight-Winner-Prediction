"""Clean the Kaggle data and label fights with an eligible winner."""

from pathlib import Path

import kagglehub
import pandas as pd

from outcome_rules import winner_methods


def check_records(table, name, id_column):
    rows, columns = table.shape
    print("\n" + name, "-", rows, "rows,", columns, "columns")
    print("Duplicate rows:", table.duplicated().sum())

    missing = table.isna().sum()
    if missing.any():
        print("Missing values by column:")
        print(missing[missing > 0].to_string())
    else:
        print("No missing values.")

    table = table.drop_duplicates()
    ids = table[id_column]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Check " + id_column + " for missing or conflicting records.")
    return table


folder = Path(kagglehub.dataset_download("jossilva3110/ufc-dataset-1994-2026"))
fights = pd.read_csv(folder / "ufc_gold_dataset_final.csv", na_values=["--"])
fighters = pd.read_csv(folder / "ufc_fighters_final.csv", na_values=["--"])
fights = check_records(fights, "Fights", "Fight_URL")
fighters = check_records(fighters, "Fighters", "Fighter_URL")

fighters["DOB"] = pd.to_datetime(fighters["DOB"], format="%Y-%m-%d")
height = fighters["Height"].str.extract(r"""^(\d+)'\s*(\d+)"$""")
height.columns = ["feet", "inches"]
if (fighters["Height"].notna() & height["feet"].isna()).any():
    raise ValueError("Expected height in feet and inches.")

height = height.astype("Int64")
fighters["Height_In"] = height["feet"] * 12 + height["inches"]
fighters["Reach_In"] = pd.to_numeric(fighters["Reach"].str.removesuffix('"'))
pounds = fighters["Weight"].str.removesuffix(" lbs.")
fighters["Weight_Lb"] = pd.to_numeric(pounds).astype("Int64")
fighters = fighters.drop(columns=["Height", "Reach", "Weight"])

for stat in ["Str_Acc", "Str_Def", "TD_Acc", "TD_Def"]:
    percent = fighters.pop(stat).str.removesuffix("%")
    fighters[stat + "_Fraction"] = pd.to_numeric(percent) / 100

fights["Event_Date"] = pd.to_datetime(fights["Event_Date"], format="%Y-%m-%d")
clock = fights["End_Time"].str.split(":", expand=True).astype(int)
clock.columns = ["minutes", "seconds"]
fights["End_Time_Sec"] = clock["minutes"] * 60 + clock["seconds"]

first_won = fights["Winner"] == fights["Fighter_1"]
second_won = fights["Winner"] == fights["Fighter_2"]
draw_or_nc = fights["Winner"] == "Draw/NC"
recognized_result = first_won | second_won | draw_or_nc
if (first_won & second_won).any() or not recognized_result.all():
    raise ValueError("A fight has an ambiguous or unrecognized winner.")

# We only know the finish and fight stats after the bout.
matchup_columns = ["Fight_URL", "Event_Date", "Fighter_1", "Fighter_2", "Weight_Class"]
eligible = (first_won | second_won) & fights.Method.isin(winner_methods)
matchups = fights.loc[eligible, matchup_columns].copy()
# Put the names in alphabetical order before labeling the winner.
swap = matchups["Fighter_1"] > matchups["Fighter_2"]
names = ["Fighter_1", "Fighter_2"]
matchups.loc[swap, names] = matchups.loc[swap, ["Fighter_2", "Fighter_1"]].to_numpy()
winner = fights.loc[matchups.index, "Winner"]
matchups["Fighter_1_Won"] = (winner == matchups["Fighter_1"]).astype(int)

output = Path(__file__).resolve().parent / "cleaned"
output.mkdir(exist_ok=True)
fights.to_csv(output / "fights.csv", index=False)
fighters.to_csv(output / "fighters.csv", index=False)
matchups.to_csv(output / "winner_model.csv", index=False)

print("\nSource Fighter 1 wins:", first_won.sum())
print("Source Fighter 2 wins:", second_won.sum())
print("Alphabetical order (1 = Fighter 1 wins, 0 = Fighter 2 wins):")
print(matchups["Fighter_1_Won"].value_counts().to_string())
print("Draws and no contests:", draw_or_nc.sum())
print("\nHow fights ended:")
print(fights["Method"].value_counts().to_string())
print("\nFive most common weight class labels:")
print(fights["Weight_Class"].value_counts().head(5).to_string())
