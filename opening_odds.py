"""Match opening odds to both fighters."""

import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from urllib.request import urlretrieve
from fighter_ratings import data, features, profiles

# Only opening lines are used. There is no price information for some fights.
release = "db-2026-12-08-2233"
database = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "fight-canon-20261208.db"
if not database.exists():
    url = "https://github.com/Jadevit/fight-canon-db/releases/download/" + release + "/canon.db"
    temp = database.with_suffix(".download")
    urlretrieve(url, temp)
    temp.replace(database)

with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
    odds = pd.read_sql_query(
        """
        SELECT a.source_id AS fight, o.fighter_id, o.open AS price, e.date
        FROM odds o JOIN fight_aliases a USING (fight_id)
        JOIN fights f USING (fight_id) JOIN events e USING (event_id)
        WHERE a.source='ufcstats' AND o.source='bestfightodds'
        AND o.book='all' AND abs(o.open)>=100
    """,
        connection,
    )
    fighter_ids = pd.read_sql_query(
        """
        SELECT DISTINCT fighter_id, source_id AS fighter FROM fighter_aliases WHERE source='ufcstats'
    """,
        connection,
    )
odds = odds.merge(fighter_ids, on="fighter_id")

profiles = profiles[~profiles.Fighter_Name.duplicated(False)].set_index("Fighter_Name")
ids = profiles.Fighter_URL.str.split("/").str[-1]
odds = odds.drop_duplicates().set_index(["fight", "fighter", "date"])
odds = odds.loc[~odds.index.duplicated(False), "price"]
for side in ["1", "2"]:
    key = pd.MultiIndex.from_arrays(
        [data.index.str.split("/").str[-1], data["Fighter_" + side].map(ids), data.Event_Date]
    )
    price = odds.reindex(key).to_numpy()
    data["Market " + side] = np.where(
        price > 0, 100 / (100 + abs(price)), abs(price) / (100 + abs(price))
    )

data["Opening log odds"] = np.log(data["Market 1"] / data["Market 2"])
stats = features + ["Previous_Wins_Diff", "Previous_Losses_Diff", "Takedowns_Per_15_Min_Diff"]
