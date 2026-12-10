import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier


def create_bin_name(col, lower, upper):
    return f"{col} in [{lower:.2f}, {upper:.2f}]"


def fixed_binarization(X_train, X_val):
    X_train_bin = pd.DataFrame(index=X_train.index)
    X_val_bin = pd.DataFrame(index=X_val.index)
    thresholds = {}

    for col in X_train.columns:
        edges = np.linspace(
            X_train[col].min(),
            X_train[col].max(),
            4
        )[1:-1]

        edges = np.unique(edges)
        thresholds[col] = edges

        train_bins = np.digitize(X_train[col], edges, right=True)
        val_bins = np.digitize(X_val[col], edges, right=True)

        for i in range(len(edges) + 1):
            lower = X_train[col].min() if i == 0 else edges[i - 1]
            upper = X_train[col].max() if i == len(edges) else edges[i]

            name = create_bin_name(col, lower, upper)

            X_train_bin[name] = train_bins == i
            X_val_bin[name] = val_bins == i

    return X_train_bin, X_val_bin, thresholds


def percentile_binarization(X_train, X_val):
    X_train_bin = pd.DataFrame(index=X_train.index)
    X_val_bin = pd.DataFrame(index=X_val.index)
    thresholds = {}

    for col in X_train.columns:
        _, edges = pd.qcut(
            X_train[col],
            q=3,
            retbins=True,
            duplicates="drop"
        )

        edges[0] = -np.inf
        edges[-1] = np.inf
        thresholds[col] = edges

        train_bins = pd.cut(
            X_train[col],
            bins=edges,
            labels=False,
            include_lowest=True
        )

        val_bins = pd.cut(
            X_val[col],
            bins=edges,
            labels=False,
            include_lowest=True
        )

        for i in range(len(edges) - 1):
            lower = edges[i]
            upper = edges[i + 1]

            name = create_bin_name(col, lower, upper)

            X_train_bin[name] = (train_bins == i).fillna(False)
            X_val_bin[name] = (val_bins == i).fillna(False)

    return X_train_bin, X_val_bin, thresholds


def entropy_binarization(X_train, X_val, y_train):
    X_train_bin = pd.DataFrame(index=X_train.index)
    X_val_bin = pd.DataFrame(index=X_val.index)
    thresholds = {}

    for col in X_train.columns:
        tree = DecisionTreeClassifier(
            criterion="entropy",
            max_leaf_nodes=3,
            random_state=42
        )

        tree.fit(X_train[[col]], y_train)

        edges = np.unique(
            tree.tree_.threshold[tree.tree_.feature != -2]
        )

        thresholds[col] = edges

        train_bins = np.digitize(X_train[col], edges, right=True)
        val_bins = np.digitize(X_val[col], edges, right=True)

        for i in range(len(edges) + 1):
            lower = X_train[col].min() if i == 0 else edges[i - 1]
            upper = X_train[col].max() if i == len(edges) else edges[i]

            name = create_bin_name(col, lower, upper)

            X_train_bin[name] = train_bins == i
            X_val_bin[name] = val_bins == i

    return X_train_bin, X_val_bin, thresholds


def prepare_folds(X, y, n_splits=5, random_state=42):
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    folds = []

    for train_idx, val_idx in cv.split(X, y):
        folds.append({
            "X_train": X.iloc[train_idx],
            "X_val": X.iloc[val_idx],
            "y_train": y.iloc[train_idx],
            "y_val": y.iloc[val_idx],
            "train_idx": train_idx,
            "val_idx": val_idx
        })

    return folds


def binarize(X_train, X_val, y_train, method="entropy"):
    if method == "entropy":
        return entropy_binarization(X_train, X_val, y_train)

    elif method == "percentiles":
        return percentile_binarization(X_train, X_val)

    elif method == "fixed":
        return fixed_binarization(X_train, X_val)

    else:
        raise ValueError(f"Unknown binarization method: {method}")
