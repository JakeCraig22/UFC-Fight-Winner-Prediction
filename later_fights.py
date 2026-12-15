"""Build pre-fight features for the later 2026 evaluation."""

import sqlite3
from collections import Counter

import numpy as np
import pandas as pd


from opening_odds import database, ids

from outcome_rules import winner_methods
from fighter_ratings import fights, minutes, ratings, strike_margin

# Carry the March 7 history forward one event date at a time.
with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
    aliases = pd.read_sql_query(
        "SELECT DISTINCT fighter_id, source_id FROM fighter_aliases WHERE source='ufcstats'",
        connection,
    )
    future = pd.read_sql_query(
        """
        SELECT e.date, f.method, f.overturned, f.no_contest, f.fight_id, f.end_round, f.end_time, p.fighter_id, n.name, n.dob,
               p.result, o.open AS price,
               (SELECT sum(td_land) FROM round_stats r WHERE r.fight_id=f.fight_id
                AND r.fighter_id=p.fighter_id AND r.source='ufcstats') AS td,
               (SELECT sum(sig_str_land) FROM round_stats r WHERE r.fight_id=f.fight_id
                AND r.fighter_id=p.fighter_id AND r.source='ufcstats') AS strikes
        FROM events e JOIN fights f USING(event_id) JOIN fight_participants p USING(fight_id)
        JOIN fighters n USING(fighter_id) LEFT JOIN odds o ON o.fight_id=f.fight_id
        AND o.fighter_id=p.fighter_id AND o.source='bestfightodds' AND o.book='all'
        WHERE e.promotion='UFC' AND e.date>'2026-03-07' AND e.date<='2026-12-08'
        ORDER BY e.date, f.fight_id, n.name, p.fighter_id
    """,
        connection,
    )
aliases = aliases[~aliases.source_id.duplicated(False)]
names = ids.rename("source_id").reset_index().merge(aliases, on="source_id")
names = names[~names.fighter_id.duplicated(False)].set_index("fighter_id").Fighter_Name
future["dob"] = pd.to_datetime(future.dob, errors="coerce")
future["key"] = future.fighter_id.map(names).fillna("id:" + future.fighter_id.astype(str))
wins = Counter(fights.Winner)
losses = Counter()
takedowns = Counter()
td_minutes = Counter(minutes)
for side, other in [("1", "2"), ("2", "1")]:
    name = fights["Fighter_" + side]
    losses.update(name[fights.Winner == fights["Fighter_" + other]])
    takedowns.update(fights.groupby(name)["F" + side + "_TD_Landed"].sum().to_dict())


def rate(total, time, name):
    return total[name] / time[name] if time[name] else np.nan


def chance(price):
    if pd.isna(price) or abs(price) < 100:
        return np.nan
    return (100 if price > 0 else abs(price)) / (100 + abs(price))


records = []
for date, card in future.groupby("date"):
    changes = Counter()
    for _, bout in card.groupby("fight_id"):
        fighter_1, fighter_2 = list(bout.itertuples())
        first, second = fighter_1.key, fighter_2.key
        gap = ratings[first] - ratings[second]
        if {fighter_1.result, fighter_2.result} != {"W", "L"}:
            continue
        win_gap = wins[first] - wins[second]
        loss_gap = losses[first] - losses[second]
        age_gap = (fighter_2.dob - fighter_1.dob).days / 365.2425
        records.append(
            {
                "Eligible": fighter_1.method in winner_methods
                and not fighter_1.overturned
                and not fighter_1.no_contest,
                "Rating gap": gap,
                "Age_Years_Diff": age_gap,
                "Strike margin gap": rate(strike_margin, minutes, first)
                - rate(strike_margin, minutes, second),
                "Experience gap": win_gap + loss_gap,
                "Previous_Wins_Diff": win_gap,
                "Previous_Losses_Diff": loss_gap,
                "Takedowns_Per_15_Min_Diff": 15
                * (rate(takedowns, td_minutes, first) - rate(takedowns, td_minutes, second)),
                "Opening log odds": np.log(chance(fighter_1.price) / chance(fighter_2.price)),
                "Date": date,
                "Fight": fighter_1.fight_id,
                "Fighter_1_Won": int(fighter_1.result == "W"),
            }
        )
        change = 32 * (int(fighter_1.result == "W") - 1 / (1 + 10 ** (-gap / 400)))
        changes[first] += change
        changes[second] -= change
    for name, change in changes.items():
        ratings[name] += change
    for _, bout in card.groupby("fight_id"):
        fighter_1, fighter_2 = list(bout.itertuples())
        for fighter, opponent in [(fighter_1, fighter_2), (fighter_2, fighter_1)]:
            name = fighter.key
            wins[name] += fighter.result == "W"
            losses[name] += fighter.result == "L"
            if pd.isna(fighter.end_time):
                continue
            mins, secs = map(int, fighter.end_time.split(":"))
            duration = 5 * (fighter.end_round - 1) + mins + secs / 60
            if pd.notna(fighter.td):
                td_minutes[name] += duration
                takedowns[name] += fighter.td
            if pd.notna(fighter.strikes) and pd.notna(opponent.strikes):
                minutes[name] += duration
                strike_margin[name] += fighter.strikes - opponent.strikes

fresh = pd.DataFrame(records)
assert fresh.Fight.is_unique and len(fresh) == (future.result == "W").sum()

fresh = fresh.loc[fresh.Eligible].copy()
