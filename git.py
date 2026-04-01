from flask import Flask, request, render_template_string
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# ----------------------------
# TRAINING DATA (Demo AI Model)
# ----------------------------
data = {
    "time": [22, 14, 23, 11, 1, 18, 21, 10, 0, 16, 20, 13, 2, 19, 8],
    "location_type": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0],  # 1=isolated, 0=public
    "lighting": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1],       # 0=poor, 1=good
    "crowd": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1],          # 0=low, 1=high
    "transport": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0],      # 1=alone, 0=safe/public
    "risk": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0]            # 1=unsafe, 0=safe
}

df = pd.DataFrame(data)

X = df[["time", "location_type", "lighting", "crowd", "transport"]]
y = df["risk"]

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# ----------------------------
# HTML TEMPLATE
# ----------------------------
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MAHILA - Women Safety AI</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Segoe UI', Arial, sans-serif;
        }

        body {
            min-height: 100vh;
            background: linear-gradient(135deg, #ff4d6d, #6a11cb, #2575fc);
            background-size: 300% 300%;
            animation: bgMove 10s ease infinite;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }

        @keyframes bgMove {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        .container {
            width: 100%;
            max-width: 1000px;
            display: grid;
            grid-template-columns: 1.1fr 1fr;
            gap: 24px;
        }

        .card {
            background: rgba(255,255,255,0.14);
            backdrop-filter: blur(18px);
            border: 1px solid rgba(255,255,255,0.25);
            border-radius: 24px;
            padding: 30px;
            box-shadow: 0 18px 50px rgba(0,0,0,0.25);
            color: white;
        }

        .left h1 {
            font-size: 42px;
            margin-bottom: 10px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        .left h1 span {
            color: #ffe082;
        }

        .left p {
            font-size: 17px;
            line-height: 1.8;
            color: #f5f5f5;
            margin-bottom: 18px;
        }

        .feature-box {
            margin-top: 18px;
            display: grid;
            gap: 12px;
        }

        .feature {
            background: rgba(255,255,255,0.12);
            padding: 14px 16px;
            border-radius: 14px;
            font-size: 15px;
        }

        .right h2 {
            text-align: center;
            margin-bottom: 18px;
            font-size: 28px;
        }

        .form-group {
            margin-bottom: 16px;
        }

        label {
            display: block;
            margin-bottom: 7px;
            font-weight: 600;
            font-size: 15px;
        }

        input, select {
            width: 100%;
            padding: 13px 14px;
            border-radius: 14px;
            border: none;
            outline: none;
            font-size: 15px;
            background: rgba(255,255,255,0.92);
        }

        .btn {
            width: 100%;
            padding: 14px;
            border: none;
            border-radius: 16px;
            background: linear-gradient(90deg, #ff416c, #ff4b2b);
            color: white;
            font-size: 18px;
            font-weight: 700;
            cursor: pointer;
            transition: 0.3s ease;
            margin-top: 8px;
        }

        .btn:hover {
            transform: translateY(-2px) scale(1.01);
            box-shadow: 0 12px 25px rgba(0,0,0,0.2);
        }

        .result {
            margin-top: 22px;
            padding: 18px;
            border-radius: 18px;
            text-align: center;
            font-size: 20px;
            font-weight: 800;
            animation: fadeIn 0.6s ease;
        }

        .safe {
            background: rgba(76, 175, 80, 0.22);
            border: 1px solid rgba(76, 175, 80, 0.55);
        }

        .unsafe {
            background: rgba(244, 67, 54, 0.22);
            border: 1px solid rgba(244, 67, 54, 0.55);
        }

        .tip-box {
            margin-top: 14px;
            padding: 14px;
            border-radius: 14px;
            background: rgba(255,255,255,0.1);
            font-size: 15px;
            line-height: 1.7;
        }

        .footer {
            text-align: center;
            margin-top: 18px;
            font-size: 13px;
            color: #f0f0f0;
            opacity: 0.9;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @media(max-width: 900px) {
            .container {
                grid-template-columns: 1fr;
            }

            .left h1 {
                font-size: 34px;
            }
        }
    </style>
</head>
<body>

<div class="container">
    <div class="card left">
        <h1>🌸 <span>MAHILA</span></h1>
        <p><b>Women Safety AI Predictor</b> helps estimate whether a travel/place situation may be <b>Safe</b> or <b>Risky</b> using a small Machine Learning model.</p>

        <div class="feature-box">
            <div class="feature">🛡️ Smart AI-based safety prediction</div>
            <div class="feature">🌙 Night / day risk awareness</div>
            <div class="feature">📍 Isolated vs public place checking</div>
            <div class="feature">🚶 Travel safety awareness support</div>
        </div>

        <div class="tip-box">
            <b>Quick Safety Tips:</b><br>
            • Share live location with trusted contact<br>
            • Avoid isolated dark areas at night<br>
            • Prefer public transport or crowded areas<br>
            • Keep emergency contacts ready
        </div>

        <div class="footer">
            Built with Flask + Pandas + NumPy + Scikit-learn
        </div>
    </div>

    <div class="card right">
        <h2>🔍 Safety Check</h2>

        <form method="POST" onsubmit="return validateForm()">
            <div class="form-group">
                <label>⏰ Time (0 to 23 hours)</label>
                <input type="number" name="time" id="time" min="0" max="23" required placeholder="Example: 22">
            </div>

            <div class="form-group">
                <label>📍 Location Type</label>
                <select name="location_type" id="location_type" required>
                    <option value="">Select</option>
                    <option value="0">Public / Open Area</option>
                    <option value="1">Isolated / Lonely Area</option>
                </select>
            </div>

            <div class="form-group">
                <label>💡 Lighting</label>
                <select name="lighting" id="lighting" required>
                    <option value="">Select</option>
                    <option value="1">Good Lighting</option>
                    <option value="0">Poor Lighting</option>
                </select>
            </div>

            <div class="form-group">
                <label>👥 Crowd</label>
                <select name="crowd" id="crowd" required>
                    <option value="">Select</option>
                    <option value="1">Crowded Area</option>
                    <option value="0">Low Crowd</option>
                </select>
            </div>

            <div class="form-group">
                <label>🚖 Travel Mode</label>
                <select name="transport" id="transport" required>
                    <option value="">Select</option>
                    <option value="0">Safe / Public Transport</option>
                    <option value="1">Traveling Alone / Unsafe Ride</option>
                </select>
            </div>

            <button class="btn" type="submit">Check Safety</button>
        </form>

        {% if prediction %}
            <div class="result {{ result_class }}">
                {{ prediction }}
            </div>

            <div class="tip-box">
                <b>AI Suggestion:</b><br>
                {{ advice }}
            </div>
        {% endif %}
    </div>
</div>

<script>
    function validateForm() {
        const time = document.getElementById("time").value;

        if (time < 0 || time > 23) {
            alert("Please enter time between 0 and 23.");
            return false;
        }
        return true;
    }
</script>

</body>
</html>
"""

# ----------------------------
# ROUTES
# ----------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    result_class = ""
    advice = ""

    if request.method == "POST":
        time = int(request.form["time"])
        location_type = int(request.form["location_type"])
        lighting = int(request.form["lighting"])
        crowd = int(request.form["crowd"])
        transport = int(request.form["transport"])

        # Using NumPy input for prediction
        input_data = np.array([[time, location_type, lighting, crowd, transport]])
        result = model.predict(input_data)[0]

        if result == 1:
            prediction = "⚠️ Risky / Unsafe Situation Detected"
            result_class = "unsafe"
            advice = "Avoid this route or situation if possible. Share your location, stay in touch with trusted people, and prefer crowded, well-lit public places."
        else:
            prediction = "✅ Safer Situation Detected"
            result_class = "safe"
            advice = "This situation appears relatively safer, but always remain alert and follow basic personal safety precautions."

    return render_template_string(
        HTML,
        prediction=prediction,
        result_class=result_class,
        advice=advice
    )

# ----------------------------
# RUN APP
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
