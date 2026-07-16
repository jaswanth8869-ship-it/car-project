from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("car_price_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:

        data = {
            "Brand": request.form["Brand"],
            "Model": request.form["Model"],
            "Year": int(request.form["Year"]),
            "City": request.form["City"],
            "Km_Driven": float(request.form["Km_Driven"]),
            "Fuel_Type": request.form["Fuel_Type"],
            "Transmission": request.form["Transmission"],
            "Seller_Type": request.form["Seller_Type"],
            "Owner_Type": request.form["Owner_Type"],
            "Mileage_kmpl": float(request.form["Mileage_kmpl"]),
            "Engine_CC": float(request.form["Engine_CC"]),
            "Max_Power_bhp": float(request.form["Max_Power_bhp"]),
            "Seats": int(request.form["Seats"])
        }

        df = pd.DataFrame([data])

        prediction = model.predict(df)[0]

        market_avg = prediction * 1.05

        return render_template(
            "index.html",
            prediction=round(prediction, 2),
            market_avg=round(market_avg, 2)
        )

    except Exception as e:
        return render_template("index.html", error=str(e))


if __name__ == "__main__":
    app.run(debug=True)