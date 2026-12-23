import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier

def euclidean_distance(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

def knn_predict(X, y, query, k):
    if not 1 <= k <= len(X):
        raise ValueError
    distances = [euclidean_distance(row, query) for row in X]
    indices = np.argsort(distances, kind='stable')[:k]
    votes = np.asarray(y)[indices]
    return int(np.sum(votes == 1) > np.sum(votes == 0))

def compute_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    return dict(
        accuracy=accuracy_score(y_true, y_pred),
        precision=p, recall=r, f1=f
    )

def build_classifiers():
    return dict(
        tree=DecisionTreeClassifier(max_depth=5, random_state=42),
        knn=make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
        nb=GaussianNB(),
        baseline=DummyClassifier(strategy='most_frequent')
    )