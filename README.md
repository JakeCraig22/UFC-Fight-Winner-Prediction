# UFC winner predictions

An analysis of UFC fight outcomes using pre-fight statistics, fighter ratings,
market odds, short-notice replacements, and missed weigh-ins.

## Project files

- `clean_ufc.py`, `build_features.py`, and `split_data.py` prepare the original data.
- `train_models.py` compares baseline, logistic regression, and decision tree models.
- `fighter_ratings.py` and `matchup_model.py` provide ratings and model fitting.
- `opening_odds.py`, `later_fights.py`, `closing_odds.py`, and
  `card_replacements.py` supply additional features and later evaluation data.
- `outcome_rules.py` defines the eligible winning methods.
- `train_final_model.py` produces the latest model results.
- `run_analysis.py` runs the full pipeline in order.

## Data sources

- [UFC dataset on Kaggle](https://www.kaggle.com/datasets/jossilva3110/ufc-dataset-1994-2026)
- [Fight Canon database](https://github.com/Jadevit/fight-canon-db)
- [MMA data and fight-week information](https://github.com/ehan03/jds-mma-data)
- [Archived UFC event calendars](https://github.com/clarencechaan/ufc-cal)
