"""Reproducible Table 1 membership-family comparison.

This module reconstructs the historic holdout and evaluates independently fitted
27-rule fuzzy classifiers. It does not evaluate the final hybrid model.
Labels in the source: 0 = Late Blight, 1 = Early Blight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

FEATURES = ("Temperature", "Humidity", "Visibility")
LABEL = "Disease in number"
FAMILIES = ("gaussian", "bell", "sigmoid")
RULES = np.asarray(list(product(range(3), repeat=3)), dtype=int)


def load_data(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    missing = set(FEATURES + (LABEL,)) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    X = df.loc[:, FEATURES].to_numpy(dtype=float)
    y = df[LABEL].to_numpy(dtype=int)
    if not np.isfinite(X).all() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Features must be finite, and labels must be binary (0/1).")
    return X, y, digest


def exact_configuration_groups(X: np.ndarray) -> np.ndarray:
    """All rows with the same exact triple receive the same group ID."""
    return pd.MultiIndex.from_arrays(X.T).factorize(sort=False)[0]


@dataclass
class FuzzyRules:
    family: str
    centres: np.ndarray
    widths: np.ndarray
    consequents: np.ndarray
    confidence: np.ndarray
    sigmoid_slope: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, family: str, sigmoid_slope: float = 2.0) -> "FuzzyRules":
        if family not in FAMILIES:
            raise ValueError(f"Unknown membership family: {family}")
        if len(X) == 0 or len(X) != len(y):
            raise ValueError("Nonempty matching X and y required")
        centres = np.quantile(X, [0.25, 0.5, 0.75], axis=0).T
        widths = (centres[:, 2] - centres[:, 0]) / 4.0
        # Avoid numerical division by zero if a training fold has constant features.
        widths = np.maximum(widths, 1e-9)
        activation = rule_activation(X, centres, widths, family, sigmoid_slope)
        support_zero = activation[y == 0].sum(axis=0)
        support_one = activation[y == 1].sum(axis=0)
        support = support_zero + support_one
        # Match historic tie-breaking: Early Blight (label=1) wins ties.
        consequents = (support_one >= support_zero).astype(int)
        confidence = np.divide(
            np.maximum(support_zero, support_one), support,
            out=np.zeros_like(support, dtype=float), where=support > 0,
        )
        return cls(family, centres, widths, consequents, confidence, sigmoid_slope)

    def predict_support(self, X: np.ndarray) -> np.ndarray:
        """Return normalised class support, columns [late(0), early(1)].

        Supports are not calibrated probabilities; avoid probability claims.
        """
        activation = rule_activation(X, self.centres, self.widths, self.family, self.sigmoid_slope)
        weighted = activation * self.confidence
        supports = np.stack([
            weighted[:, self.consequents == 0].sum(axis=1),
            weighted[:, self.consequents == 1].sum(axis=1),
        ], axis=1)
        totals = supports.sum(axis=1, keepdims=True)
        return np.divide(supports, totals, out=np.full_like(supports, 0.5), where=totals > 0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        # np.argmax favours label 0 on exact tie; historic rule predicts 1.
        s = self.predict_support(X)
        return (s[:, 1] >= s[:, 0]).astype(int)


def rule_activation(
    X: np.ndarray, centres: np.ndarray, widths: np.ndarray,
    family: str, sigmoid_slope: float,
) -> np.ndarray:
    memberships = []
    for k in range(3):
        v = X[:, k, None]
        c = centres[k, None, :]
        w = widths[k]
        if family == "gaussian":
            m = np.exp(-0.5 * ((v - c) / w) ** 2)
        elif family == "bell":
            # Original exploratory bell slope was b=2: exponent=2*b=4.
            m = 1.0 / (1.0 + np.abs((v - c) / w) ** 4)
        elif family == "sigmoid":
            def logistic(z: np.ndarray) -> np.ndarray:
                return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))
            m = np.concatenate([
                logistic(-sigmoid_slope * (v - c[:, :1])),
                logistic(sigmoid_slope * (v - c[:, :1]))
                * logistic(-sigmoid_slope * (v - c[:, 2:])),
                logistic(sigmoid_slope * (v - c[:, 2:])),
            ], axis=1)
        else:
            raise ValueError(f"Unknown family {family}")
        memberships.append(m)
    return (memberships[0][:, RULES[:, 0]]
            * memberships[1][:, RULES[:, 1]]
            * memberships[2][:, RULES[:, 2]])


def evaluate(X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, family: str) -> dict:
    model = FuzzyRules.fit(X[train], y[train], family)
    predictions = model.predict(X[test])
    return {
        "family": family, "n_train": int(len(train)), "n_test": int(len(test)),
        "accuracy": float(accuracy_score(y[test], predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y[test], predictions)),
        "macro_f1": float(f1_score(y[test], predictions, average="macro")),
        "correct": int(np.sum(predictions == y[test])),
    }


def run_holdout(X: np.ndarray, y: np.ndarray, seed: int) -> list[dict]:
    train, test = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=seed)
    return [evaluate(X, y, train, test, f) for f in FAMILIES]


def run_grouped(X: np.ndarray, y: np.ndarray, seed: int, n_splits: int = 5) -> dict:
    groups = exact_configuration_groups(X)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for fold_id, (train, test) in enumerate(splitter.split(X, y, groups), start=1):
        assert set(groups[train]).isdisjoint(set(groups[test]))
        for f in FAMILIES:
            folds.append({"fold": fold_id, **evaluate(X, y, train, test, f)})
    summary = {}
    for family in FAMILIES:
        accuracies = [row["accuracy"] for row in folds if row["family"] == family]
        summary[family] = {
            "mean_accuracy": float(np.mean(accuracies)),
            "sample_std_accuracy": float(np.std(accuracies, ddof=1)),
        }
    return {"folds": folds, "summary": summary}


def run_nested(X: np.ndarray, y: np.ndarray, seed: int, outer: int = 5, inner: int = 3) -> dict:
    """Outer grouped test is never used for family selection.

    This evaluates *selection of membership family*, not a fixed family chosen
    retrospectively from test performance. Inner fold sizes may vary.
    """
    groups = exact_configuration_groups(X)
    outer_cv = StratifiedGroupKFold(n_splits=outer, shuffle=True, random_state=seed)
    outcomes = []
    for fold, (train, test) in enumerate(outer_cv.split(X, y, groups), start=1):
        assert set(groups[train]).isdisjoint(set(groups[test]))
        inner_cv = StratifiedGroupKFold(n_splits=inner, shuffle=True, random_state=seed + fold)
        scores = {family: [] for family in FAMILIES}
        for in_train, in_val in inner_cv.split(X[train], y[train], groups[train]):
            for family in FAMILIES:
                fitted = FuzzyRules.fit(X[train][in_train], y[train][in_train], family)
                prediction = fitted.predict(X[train][in_val])
                scores[family].append(float(accuracy_score(y[train][in_val], prediction)))
        averages = {f: float(np.mean(s)) for f, s in scores.items()}
        # Stable family ordering resolves an exact inner-score tie.
        selected = max(FAMILIES, key=lambda f: averages[f])
        result = evaluate(X, y, train, test, selected)
        outcomes.append({"outer_fold": fold, "selected_by_inner_cv": selected,
                         "inner_cv_mean_accuracies": averages, **result})
    outer_scores = [v["accuracy"] for v in outcomes]
    return {"folds": outcomes, "mean_outer_accuracy": float(np.mean(outer_scores)),
            "sample_std_outer_accuracy": float(np.std(outer_scores, ddof=1))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset .xlsx or .csv")
    parser.add_argument("--output", type=Path, default=Path("results/table1_results.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["holdout", "grouped", "nested", "all"], default="all")
    args = parser.parse_args()
    X, y, digest = load_data(args.data)
    result = {
        "dataset_sha256": digest,
        "n_records": int(len(y)),
        "n_unique_predictor_triples": int(len(np.unique(X, axis=0))),
        "source_label_definition": {"0": "Late Blight", "1": "Early Blight"},
        "features": list(FEATURES), "random_state": args.seed,
        "environment": {"numpy": np.__version__, "pandas": pd.__version__},
        "analysis_note": "Reconstruction; not the submitted hybrid classifier. Original historical results used a fixed Gaussian rule base for non-Gaussian families.",
    }
    import sklearn
    result["environment"]["scikit_learn"] = sklearn.__version__
    if args.mode in {"holdout", "all"}:
        result["corrected_holdout"] = run_holdout(X, y, args.seed)
    if args.mode in {"grouped", "all"}:
        result["grouped_cv"] = run_grouped(X, y, args.seed)
    if args.mode in {"nested", "all"}:
        result["nested_grouped_cv"] = run_nested(X, y, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")
    for label, rows in result.items():
        if label == "corrected_holdout":
            print("Corrected 70:30 holdout:", {v["family"]: round(v["accuracy"], 6) for v in rows})
        if label == "grouped_cv":
            print("Grouped CV mean accuracy:", {k: round(v["mean_accuracy"], 6) for k, v in rows["summary"].items()})
        if label == "nested_grouped_cv":
            print("Nested grouped selection accuracy:", round(rows["mean_outer_accuracy"], 6))


if __name__ == "__main__":
    main()
