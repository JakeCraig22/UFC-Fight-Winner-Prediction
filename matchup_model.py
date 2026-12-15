"""Logistic regression for features stored as Fighter 1 minus Fighter 2."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_matchup_model(training, columns):
    differences = training[columns].fillna(0)
    winner = training["Fighter_1_Won"]

    # Swapping the fighters reverses each difference and the winner label.
    inputs = pd.concat([differences, -differences])
    labels = pd.concat([winner, 1 - winner])
    model = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(fit_intercept=False))
    model.fit(inputs, labels)
    return model
