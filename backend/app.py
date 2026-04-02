from flask import Flask, jsonify
from flask_cors import CORS
import random

# Create app
app = Flask(__name__)

# Enable CORS (VERY IMPORTANT)
CORS(app)

# 🔥 Live API route
@app.route('/api/live')
def live_data():
    students = [
        {"name": "Janani"},
        {"name": "Rahul"},
        {"name": "Priya"},
        {"name": "Arun"},
        {"name": "Sneha"}
    ]

    data = []

    for student in students:
        score = random.randint(30, 100)

        # Recommendation logic
        if score < 50:
            recommendation = "Needs attention"
        elif score < 80:
            recommendation = "Moderate attention"
        else:
            recommendation = "Highly attentive"

        data.append({
            "name": student["name"],
            "score": score,
            "recommendation": recommendation
        })

    return jsonify(data)

# 🚀 Run server
@app.route("/")
def home():
    return "Smart Classroom API Running 🚀"
    if __name__ == '__main__':
    print("🔥 Smart Classroom API is running 🚀")
    app.run(host='0.0.0.0', port=5000, debug=True)
