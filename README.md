# UFC winner predictions

An analysis of UFC fight outcomes using pre-fight statistics, fighter ratings,
market odds, short-notice replacements, and missed weigh-ins.

Open [ufc_predictions.ipynb](ufc_predictions.ipynb) to view the analysis and saved
charts. The [project report](Project%20Report.pdf) is also included.

The latest model correctly picked 318 of 450 later evaluation fights (70.67%).
These are retrospective results; validation and later evaluation groups were
examined during development.

## Run locally

Use Python 3.11 or later. From the project folder:

```sh
python -m pip install -r requirements.txt
python -m notebook ufc_predictions.ipynb
```

The `cleaned/` folder includes the data and results needed to run the notebook
without rebuilding the analysis.

To download the source data and rebuild all features, splits, model results, and
the decision tree diagram:

```sh
python run_analysis.py
```

Rebuilding requires internet access and Git. The scripts download source data
from Kaggle and GitHub and cache external odds data and calendar history outside
the project folder. Rebuilding replaces the generated files in `cleaned/`.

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
