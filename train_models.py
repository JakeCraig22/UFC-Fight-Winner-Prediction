"""Train three classifiers and save the results used in the notebook."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.tree import DecisionTreeClassifier, plot_tree

folder = Path(__file__).resolve().parent / "cleaned" / "splits"


def load_split(name):
    inputs = pd.read_csv(folder / (name + "_X.csv"))
    target = pd.read_csv(folder / (name + "_y.csv"))["Fighter_1_Won"]
    return inputs, target


train_x, train_y = load_split("train")
valid_x, valid_y = load_split("validation")

models = [("Majority baseline", "Most frequent", DummyClassifier(strategy="most_frequent"))]
for regularization_c in [0.01, 0.1, 1, 10]:
    model = LogisticRegression(C=regularization_c, max_iter=2000)
    models.append(("Logistic regression", "C = " + str(regularization_c), model))

for depth in [2, 4, 8, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    models.append(("Decision tree", "Depth = " + str(depth), model))

scores = []
selected = {}
best_scores = {}
for name, setting, model in models:
    model.fit(train_x, train_y)
    train_score = model.score(train_x, train_y)
    valid_score = model.score(valid_x, valid_y)
    scores.append([name, setting, train_score, valid_score])
    if valid_score > best_scores.get(name, -1):
        best_scores[name] = valid_score
        selected[name] = model

comparison = pd.DataFrame(
    scores, columns=["Model", "Setting", "Training accuracy", "Validation accuracy"]
)
print(comparison.round(4).to_string(index=False))

test_x, test_y = load_split("test")
results = []
counts = []
for name, model in selected.items():
    predicted = model.predict(test_x)
    results.append(
        [
            name,
            accuracy_score(test_y, predicted),
            precision_score(test_y, predicted, zero_division=0),
            recall_score(test_y, predicted),
            f1_score(test_y, predicted),
        ]
    )
    matrix = confusion_matrix(test_y, predicted, labels=[0, 1])
    counts.append([name, *matrix.ravel()])
    print("\n" + name)
    print(
        pd.DataFrame(
            matrix, index=["Actual F2", "Actual F1"], columns=["Predicted F2", "Predicted F1"]
        )
    )

test_scores = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
print(test_scores.round(4).to_string(index=False))

output = folder.parent / "results"
output.mkdir(exist_ok=True)

test_scores.to_csv(output / "original_test_scores.csv", index=False)
pd.DataFrame(counts, columns=["Model", "TN", "FP", "FN", "TP"]).to_csv(
    output / "original_confusion.csv", index=False
)

tree = selected["Decision tree"]
importance = pd.Series(tree.feature_importances_, index=train_x.columns, name="Importance")
importance[importance > 0].sort_values().to_csv(
    output / "tree_importance.csv", index_label="Feature"
)
# The notebook displays this diagram from the model evaluated above.
fig, ax = plt.subplots(figsize=(26, 8))
plot_tree(
    tree,
    feature_names=train_x.columns.str.replace("_", " ").tolist(),
    class_names=["Fighter 2", "Fighter 1"],
    filled=True,
    impurity=False,
    label="root",
    precision=2,
    fontsize=8,
    rounded=True,
    ax=ax,
)
ax.set_title("How the depth-four tree picks a winner", fontsize=18)
fig.tight_layout()
fig.savefig(output / "decision_tree.svg", bbox_inches="tight")
plt.close(fig)
