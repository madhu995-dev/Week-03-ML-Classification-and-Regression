"""Wine dataset classification comparison for Week 3."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target

    # 60% train, 20% validation, 20% final test; stratification preserves class proportions.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=42))
        ]),
        "KNN (k=5)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM (RBF)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0))
        ]),
    }

    rows = []
    fitted = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_val)
        score = accuracy_score(y_val, pred)
        rows.append({"Model": name, "Validation accuracy": score})
        fitted[name] = pipeline

    results = pd.DataFrame(rows).sort_values(
        "Validation accuracy", ascending=False
    ).reset_index(drop=True)
    chosen_name = results.loc[0, "Model"]
    chosen_model = fitted[chosen_name]

    # The held-out test set is used only after validation-based model selection.
    test_pred = chosen_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)

    # Explicit two-classifier comparison requested in the task description.
    two_model_rows = results[results["Model"].isin(
        ["Logistic Regression", "SVM (RBF)"]
    )]

    report = []
    report.append("WEEK 3 – CLASSIFICATION RESULTS")
    report.append("=" * 38)
    report.append(f"Dataset: scikit-learn built-in Wine dataset")
    report.append(f"Rows: {len(X)} | Features: {X.shape[1]} | Classes: {y.nunique()}")
    report.append("Split: 60% train / 20% validation / 20% held-out test (stratified)")
    report.append("")
    report.append("Validation comparison (all three required classifiers):")
    report.append(results.to_string(index=False, formatters={"Validation accuracy": "{:.4f}".format}))
    report.append("")
    report.append("Focused two-classifier comparison (Logistic Regression vs SVM):")
    report.append(two_model_rows.to_string(index=False, formatters={"Validation accuracy": "{:.4f}".format}))
    report.append("")
    report.append(f"Selected model by validation accuracy: {chosen_name}")
    report.append(f"Held-out test accuracy: {test_accuracy:.4f}")
    report.append("")
    report.append("Held-out test classification report:")
    report.append(classification_report(y_test, test_pred, target_names=wine.target_names, zero_division=0))
    report.append("Confusion matrix (rows = actual, columns = predicted):")
    report.append(str(confusion_matrix(y_test, test_pred)))
    report.append("")
    report.append("Observation: Validation scores are used for model selection; the held-out test score is reported only for the selected model.")
    report.append("Limit: This is a small teaching dataset and does not establish performance in a real deployment.")

    output = "\n".join(report)
    print(output)
    (OUT / "classification_report.txt").write_text(output, encoding="utf-8")
    results.to_csv(OUT / "classification_validation_scores.csv", index=False)

if __name__ == "__main__":
    main()
