import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
SEED = 42


def load():
    data = pd.read_csv(ROOT / "data" / "processed.cleveland.data", header=None, names=COLUMNS, na_values="?")
    data["target"] = (data["target"] > 0).astype(int)
    return data


def clean(data):
    report = {"rows": len(data), "missing_values": int(data.isnull().sum().sum())}
    data = data.dropna()
    report["rows_after_dropping_missing"] = len(data)
    report["duplicates"] = int(data.duplicated().sum())
    data = data.drop_duplicates()
    report["rows_after_cleaning"] = len(data)
    report["disease_rate"] = round(float(data["target"].mean()), 3)
    return data, report


def models():
    return {
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Random Forest (100 trees)": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM (RBF)": SVC(kernel="rbf"),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    }


def evaluate(data, label):
    X = data.drop(columns=["target", "sex"])
    y = data["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, matrices = [], {}
    for name, model in models().items():
        pipe = make_pipeline(StandardScaler(), model)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        cv_scores = cross_val_score(make_pipeline(StandardScaler(), model), X, y, cv=cv, scoring="accuracy")
        rows.append({
            "group": label,
            "model": name,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "test_accuracy": round(accuracy_score(y_test, pred), 3),
            "precision": round(precision_score(y_test, pred, zero_division=0), 3),
            "recall": round(recall_score(y_test, pred, zero_division=0), 3),
            "f1": round(f1_score(y_test, pred, zero_division=0), 3),
            "cv_accuracy_mean": round(float(cv_scores.mean()), 3),
            "cv_accuracy_std": round(float(cv_scores.std()), 3),
        })
        matrices[name] = (y_test, pred)
    return rows, matrices


def plot_matrices(matrices, label, path):
    fig, axes = plt.subplots(1, len(matrices), figsize=(4 * len(matrices), 3.6))
    for ax, (name, (y_true, y_pred)) in zip(axes, matrices.items()):
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False, display_labels=["No disease", "Disease"], cmap="Blues")
        ax.set_title(name, fontsize=10)
    fig.suptitle(f"Confusion matrices ({label})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    data, report = clean(load())
    print(json.dumps(report, indent=2))
    all_rows = []
    groups = {"male": data[data["sex"] == 1], "female": data[data["sex"] == 0]}
    for label, subset in groups.items():
        rows, matrices = evaluate(subset, label)
        all_rows.extend(rows)
        plot_matrices(matrices, label, ROOT / "docs" / f"confusion_{label}.png")
    results = pd.DataFrame(all_rows)
    results.to_csv(ROOT / "docs" / "results.csv", index=False)
    print(results.to_string(index=False))
    (ROOT / "docs" / "data_report.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4))
    pivot = results.pivot(index="model", columns="group", values="cv_accuracy_mean")
    pivot.plot.bar(ax=ax, rot=20)
    ax.set_ylabel("5-fold CV accuracy")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Cross-validated accuracy by model and sex")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "cv_accuracy.png", dpi=110)


if __name__ == "__main__":
    main()
