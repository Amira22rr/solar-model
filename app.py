from flask import Flask, request, jsonify
import joblib
import numpy as np

# 📌 Load trained model & scaler
model = joblib.load("solar_model.pkl")
scaler = joblib.load("scaler.pkl")

# 📌 Initialize Flask App
app = Flask(__name__)

@app.route('/')
def home():
    return jsonify({"message": "Solar Efficiency Prediction API is Running!"})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 📌 Get JSON data from request
        data = request.get_json()

        # 📌 Check if all required fields are present
        required_fields = ['temperature', 'humidity', 'cloud_coverage', 'wind_speed', 'solar_radiation', 'sunshine_duration']
        if not all(field in data for field in required_fields):
            return jsonify({"error": "Missing required input fields"}), 400

        # 📌 Convert input data to NumPy array
        features = np.array([
            data['temperature'],
            data['humidity'],
            data['cloud_coverage'],
            data['wind_speed'],
            data['solar_radiation'],
            data['sunshine_duration']
        ]).reshape(1, -1)

        # 📌 Scale input
        features_scaled = scaler.transform(features)

        # 📌 Make Prediction
        prediction = model.predict(features_scaled)[0]

        # 📌 Ensure result is between 0 and 100%
        prediction = max(0, min(100, float(prediction)))

        # 📌 Determine Recommendation Based on Efficiency
        if prediction < 30:
            recommendation = "The solar efficiency is quite low. It might be beneficial to check for obstructions or clean the solar panels. Also, check if the system is properly aligned to the sun's position."
        elif 30 <= prediction < 60:
            recommendation = "Solar efficiency is moderate. Consider checking your location's weather conditions and possibly adjusting your panel setup for better exposure to sunlight."
        elif 60 <= prediction < 80:
            recommendation = "Good efficiency levels. However, you can still optimize energy by ensuring maximum sunlight exposure and monitoring any changes in weather conditions."
        else:
            recommendation = "Excellent efficiency! Your system is working optimally. Keep monitoring the weather and make sure the panels are clean and aligned for maximum performance."

        # 📌 Return Result and Recommendation
        return jsonify({
            "solar_efficiency": round(prediction, 2),
            "recommendation": recommendation
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 📌 Run the API
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
