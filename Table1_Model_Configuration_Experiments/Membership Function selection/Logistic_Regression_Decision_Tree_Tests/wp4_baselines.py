"""WP4 conventional baselines: grouped five-fold outer CV, grouped inner model selection.

Dataset: original 4020 rows in unchanged order.
Late Blight (original class code 0) is positive class 1 for evaluation.
No inferential statistical tests; descriptive fold results only.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, log_loss, brier_score_loss

FEATURES = ["Temperature", "Humidity", "Visibility"]
def run(data_path, fold_path, output_path):
    xdf = pd.read_excel(data_path)
    folds = pd.read_csv(fold_path)
    assert len(xdf) == 4020 and len(folds) == len(xdf)
    assert sorted(folds.Row_Index.to_list()) == list(range(len(xdf)))
    folds = folds.set_index("Row_Index").loc[np.arange(len(xdf)), "Fold"].to_numpy()
    assert set(folds) == {1,2,3,4,5}
    X = xdf[FEATURES].to_numpy(float)
    y = (xdf["Disease in number"].to_numpy(int) == 0).astype(int)
    assert set(y) == {0,1}
    groups = pd.factorize(pd.MultiIndex.from_frame(xdf[FEATURES]))[0]
    models = {
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)),
            {"logisticregression__C": [0.1,1.0,10.0]}
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [3,5,8,None], "min_samples_leaf": [1,5,20]}
        ),
    }
    rows, oof, selections = [], [], []
    for fold in sorted(set(folds)):
        train, test = np.where(folds != fold)[0], np.where(folds == fold)[0]
        assert not (set(groups[train]) & set(groups[test]))
        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        for name, (estimator, grid) in models.items():
            search=GridSearchCV(estimator, grid, cv=inner_cv, scoring="roc_auc",
                                n_jobs=1, refit=True, error_score="raise")
            search.fit(X[train], y[train], groups=groups[train])
            proba=search.best_estimator_.predict_proba(X[test])[:,1]
            hard=search.best_estimator_.predict(X[test])
            rows.append({
                "fold": int(fold), "model": name, "n_test":len(test),
                "accuracy": accuracy_score(y[test],hard),
                "macro_f1":f1_score(y[test],hard,average="macro"),
                "late_blight_recall":recall_score(y[test],hard),
                "auc":roc_auc_score(y[test],proba),
                "log_loss":log_loss(y[test],proba,labels=[0,1]),
                "brier":brier_score_loss(y[test],proba)
            })
            selections.append({"fold":int(fold),"model":name,
                               "best_params":json.dumps(search.best_params_),
                               "inner_mean_auc":search.best_score_})
            for i,yp,ps in zip(test,hard,proba):
                oof.append({"row_index":int(i),"fold":int(fold),"model":name,
                            "actual_late":int(y[i]),"predicted_late":int(yp),
                            "late_probability":float(ps)})
    out=Path(output_path);out.mkdir(exist_ok=True,parents=True)
    fd=pd.DataFrame(rows)
    fd.to_csv(out/"fold_metrics.csv",index=False)
    pd.DataFrame(oof).sort_values(["model","row_index"]).to_csv(out/"oof_predictions.csv",index=False)
    pd.DataFrame(selections).to_csv(out/"selected_hyperparameters.csv",index=False)
    summary=fd.groupby("model",sort=False)[["accuracy","macro_f1","late_blight_recall","auc","log_loss","brier"]].mean()
    summary.to_csv(out/"mean_metrics.csv")
    with open(out/"run_metadata.json","w") as f:
        json.dump({"n_rows":len(xdf),"fold_sizes":{str(f):int((folds==f).sum()) for f in sorted(set(folds))},
                   "positive_class":"Late Blight (original code 0)",
                   "features":FEATURES, "scikit_learn_version":sklearn.__version__,
                   "outer_folds":"fixed corrected group-aware assignment CSV",
                   "inner_cv":"StratifiedGroupKFold(3,shuffle=True,random_state=42)",
                   "hyperparameter_selection":"train-only inner ROC-AUC maximization",
                   "metrics":"unweighted mean of five outer folds"},f,indent=2)
    print(summary.round(6).to_string())
    return summary

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="Disease with Weather.xlsx")
    ap.add_argument("--folds",default="grouped_folds_corrected_reference.csv")
    ap.add_argument("--out",default="results")
    a=ap.parse_args()
    run(a.data,a.folds,a.out)
