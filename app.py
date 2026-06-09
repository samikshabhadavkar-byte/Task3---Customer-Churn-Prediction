from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        tenure = float(request.form["tenure"])
        monthly = float(request.form["monthly"])

        total = float(request.form["total"])

        features = np.array([
            [tenure, monthly, total]
        ])

        result = model.predict(features)

        if result[0] == 1:
            prediction = "Customer Will Churn"
        else:
            prediction = "Customer Will Stay"

    return render_template(
        "index.html",
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)