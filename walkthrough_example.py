"""Separate small example folder for reproducing a basic supervised-learning walkthrough.

The original Sheet 3 walkthrough was not included with the supplied screenshots.
Replace the illustrative values below with the exact Sheet 3 inputs if required.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    # Tiny local illustrative dataset: hours studied -> pass/fail.
    data = pd.DataFrame({
        "hours_studied": [1, 2, 2.5, 3, 4, 4.5, 5, 6, 6.5, 7, 8, 9],
        "passed":        [0, 0,   0, 0, 0,   1, 1, 1,   1, 1, 1, 1]
    })
    X = data[["hours_studied"]]
    y = data["passed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    result = (
        "ILLUSTRATIVE WALKTHROUGH REPRODUCTION\n"
        "Input: locally defined hours_studied feature; target: passed (0/1).\n"
        f"Test accuracy: {accuracy:.3f}\n"
        "This example is not represented as the exact Sheet 3 walkthrough; "
        "the original Sheet 3 material was not supplied."
    )
    print(result)
    (OUT / "walkthrough_report.txt").write_text(result, encoding="utf-8")

if __name__ == "__main__":
    main()
