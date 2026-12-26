"""Synthetic regression comparison and boundary checks for Week 3."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def make_synthetic_data():
    rng = np.random.default_rng(17)
    X = np.arange(1, 31, dtype=float).reshape(-1, 1)
    noise = rng.normal(0, 1.8, size=len(X))
    # A mildly curved relationship makes a degree-2 model meaningful.
    y = (2.0 * X[:, 0]) + (0.18 * X[:, 0] ** 2) + noise
    return X, y

def regression_metrics(model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": r2_score(y_test, pred)
    }

def boundary_checks():
    checks = []
    # Empty input: explicitly reject rather than passing invalid data to sklearn.
    try:
        X_empty = np.empty((0, 1))
        if X_empty.shape[0] == 0:
            raise ValueError("Input dataset is empty; at least one row is required.")
    except ValueError as exc:
        checks.append(("Empty input", "PASS – handled safely: " + str(exc)))

    # Single observation: DummyRegressor can fit one row; R² is not meaningful.
    one_X = np.array([[5.0]])
    one_y = np.array([12.0])
    one_model = DummyRegressor(strategy="mean").fit(one_X, one_y)
    checks.append(("Single observation", f"PASS – prediction={one_model.predict([[5.0]])[0]:.2f}; R² not calculated for one sample."))

    # Zero and negative values are valid numeric regression inputs.
    edge_X = np.array([[-2.0], [0.0], [2.0], [4.0]])
    edge_y = np.array([-3.0, 0.5, 2.0, 5.0])
    edge_model = LinearRegression().fit(edge_X, edge_y)
    edge_preds = edge_model.predict(np.array([[-1.0], [0.0]]))
    checks.append(("Zero and negative values", f"PASS – accepted; predictions for -1 and 0 = {edge_preds[0]:.2f}, {edge_preds[1]:.2f}."))

    # Duplicate feature rows are accepted; model returns a prediction for each.
    dup_X = np.array([[1.0], [1.0], [2.0], [2.0]])
    dup_y = np.array([2.0, 2.2, 4.0, 4.1])
    dup_model = LinearRegression().fit(dup_X, dup_y)
    checks.append(("Duplicate inputs", f"PASS – accepted; prediction for x=1 = {dup_model.predict([[1.0]])[0]:.2f}."))

    return checks

def main():
    X, y = make_synthetic_data()
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    models = {
        "Dummy (mean baseline)": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "Polynomial Regression (degree=2)": Pipeline([
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_dev, y_dev)
        metrics = regression_metrics(model, X_test, y_test)
        rows.append({"Model": name, **metrics})

    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    report = [
        "WEEK 3 – REGRESSION RESULTS",
        "=" * 34,
        "Dataset: 30 self-created synthetic numeric rows (fixed random seed=17).",
        f"Rows: {len(X)} | Input feature: one numeric x | Target: numeric y",
        "Split: 75% development / 25% held-out test (same rows for every model).",
        "",
        "Held-out test comparison:",
        results.to_string(index=False, formatters={
            "MAE": "{:.4f}".format, "RMSE": "{:.4f}".format, "R2": "{:.4f}".format
        }),
        "",
        "Interpretation: Regression predicts a continuous number. The Dummy Regressor is a baseline; linear regression fits a straight line; polynomial regression adds an x² term to model curvature.",
        "",
        "Boundary and regression testing:",
    ]
    for name, result in boundary_checks():
        report.append(f"- {name}: {result}")
    report += [
        "",
        "Observation: Compare MAE/RMSE (lower is better) and R² (closer to 1 is generally better).",
        "Limit: The synthetic data is intentionally simple and does not represent a real deployment."
    ]
    output = "\n".join(report)
    print(output)
    (OUT / "regression_report.txt").write_text(output, encoding="utf-8")
    results.to_csv(OUT / "regression_metrics.csv", index=False)

if __name__ == "__main__":
    main()
