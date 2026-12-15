"""Attach near-fight-time odds, using opening odds when closing prices are missing."""

import sqlite3

import numpy as np
import pandas as pd


from later_fights import fresh, future
from opening_odds import database, fighter_ids, ids

from fighter_ratings import data

with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
    closing = pd.read_sql_query(
        """
        SELECT a.source_id AS fight, o.fight_id, o.fighter_id, e.date, o.close_low, o.close_high
        FROM odds o JOIN fight_aliases a USING (fight_id)
        JOIN fights f USING (fight_id) JOIN events e USING (event_id)
        WHERE a.source='ufcstats' AND o.source='bestfightodds' AND o.book='all'
          AND abs(o.close_low)>=100 AND abs(o.close_high)>=100
    """,
        connection,
    )


# Use the midpoint in probability space. No single bookmaker close is available.
def implied(price):
    return np.where(price > 0, 100, abs(price)) / (100 + abs(price))


closing["Midpoint"] = (implied(closing.close_low) + implied(closing.close_high)) / 2

by_id = closing.drop_duplicates(["fight_id", "fighter_id"]).set_index(["fight_id", "fighter_id"])
later = future.copy()
keys = pd.MultiIndex.from_frame(later[["fight_id", "fighter_id"]])
later["Midpoint"] = by_id.Midpoint.reindex(keys).to_numpy()
paired = later.groupby("fight_id", sort=False).Midpoint.agg(list)
late_line = paired.map(lambda pair: np.log(pair[0] / pair[1]))
fresh["Late log odds"] = fresh.Fight.map(late_line).fillna(fresh["Opening log odds"])

closing = closing.merge(fighter_ids, on="fighter_id")
closing = closing.set_index(["fight", "fighter", "date"])
closing = closing.loc[~closing.index.duplicated(False)]
for side in ["1", "2"]:
    keys = pd.MultiIndex.from_arrays(
        [data.index.str.split("/").str[-1], data["Fighter_" + side].map(ids), data.Event_Date]
    )
    data["Close " + side] = closing.Midpoint.reindex(keys).to_numpy()
data["Late log odds"] = np.log(data["Close 1"] / data["Close 2"])
data["Late log odds"] = data["Late log odds"].fillna(data["Opening log odds"])
