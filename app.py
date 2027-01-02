import pandas as pd
from flask import Flask, render_template, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

app = Flask(__name__)


def train_model():
    """Train the same Random Forest as in the notebook (runs only once)."""
    df = pd.read_csv("Churn_Modelling.csv")
    data = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
    data = pd.get_dummies(data, columns=["Geography", "Gender"],
                          drop_first=True, dtype=int)

    X = data.drop(columns="Exited")
    y = data["Exited"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5,
        class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)
    return model, X.columns


model, columns = train_model()


@app.route("/", methods=["GET", "POST"])
def home():
    risk = None
    chart = None
    form = request.form

    if request.method == "POST":
        customer = pd.DataFrame([{
            "CreditScore": int(form["credit_score"]),
            "Age": int(form["age"]),
            "Tenure": int(form["tenure"]),
            "Balance": float(form["balance"]),
            "NumOfProducts": int(form["products"]),
            "HasCrCard": int(form["has_card"]),
            "IsActiveMember": int(form["active"]),
            "EstimatedSalary": float(form["salary"]),
            "Geography_Germany": int(form["country"] == "Germany"),
            "Geography_Spain": int(form["country"] == "Spain"),
            "Gender_Male": int(form["gender"] == "Male"),
        }])[columns]
        risk = round(model.predict_proba(customer)[0, 1] * 100)
        ages = [20, 30, 40, 50, 60, 70]
        rows = pd.concat([customer] * len(ages), ignore_index=True)
        rows["Age"] = ages
        scores = model.predict_proba(rows)[:, 1] * 100
        chart = [(a, round(s)) for a, s in zip(ages, scores)]

    return render_template("index.html", risk=risk, form=form, chart=chart)


if __name__ == "__main__":
    app.run(debug=True)