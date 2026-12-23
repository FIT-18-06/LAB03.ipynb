import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier

def entropy(labels):
    p = pd.Series(labels, dtype=object).value_counts(normalize=True)
    return float(-np.sum(p * np.log2(p)))

def gini_impurity(labels):
    if not len(labels):
        return 0
    p = pd.Series(labels).value_counts(normalize=True)
    return float(1 - np.sum(p ** 2))

def information_gain(data, feature, target):
    if data.empty:
        return 0
    return entropy(data[target]) - sum(
        len(group) / len(data) * entropy(group[target])
        for _, group in data.groupby(feature)
    )

def train_decision_tree(X, y, max_depth):
    return DecisionTreeClassifier(
        max_depth=max_depth, criterion='entropy', random_state=42
    ).fit(X, y)