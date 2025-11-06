from flask import Flask, request, jsonify
import joblib
import pandas as pd
from features import extract_handcrafted_features
from scipy.sparse import hstack

app = Flask(__name__)

# =========================
# Load trained hybrid model
# =========================
try:
    print("📦 Loading model artifacts...")
    artifacts = joblib.load("hybrid_phish_model.joblib")
    model = artifacts["model"]
    vectorizer = artifacts["vectorizer"]
    scaler = artifacts["scaler"]
    print("✅ Model loaded successfully.")
except Exception as e:
    print("❌ Error loading model:", e)
    model = vectorizer = scaler = None


# =========================
# Default Route
# =========================
@app.route("/", methods=["GET"])
def home():
    return "<h2>✅ Phishing Email Detection Backend is Running</h2>"


# =========================
# Prediction Route
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # ---- Parse input data ----
        data = request.get_json(force=True)
        subject = data.get("subject", "")
        sender = data.get("sender", "")
        body = data.get("body", "")

        if not model or not vectorizer or not scaler:
            return jsonify({"error": "Model not loaded properly"}), 500

        # ---- Combine text ----
        combined_text = f"{subject} {body}".strip()

        # ---- TF-IDF Features ----
        X_text = vectorizer.transform([combined_text])

        # ---- Handcrafted Features ----
        handcrafted = extract_handcrafted_features(subject, body, sender)
        handcrafted_df = pd.DataFrame([handcrafted])
        X_meta = scaler.transform(handcrafted_df)

        # ---- Combine All Features ----
        X_combined = hstack([X_text, X_meta])

        # ---- Model Prediction ----
        prob = model.predict_proba(X_combined)

        # Handle 1-class or 2-class model outputs safely
        if prob.shape[1] == 1:
            phishing_prob = float(prob[0][0]) * 100
        else:
            phishing_prob = float(prob[0][1]) * 100

        # ---- Decision Logic ----
        if phishing_prob >= 50:
            label = "Phishing Email"
        elif 35 <= phishing_prob < 50:
            label = "Suspicious Email (Low Confidence)"
        else:
            label = "Safe Email"

        # ---- Return JSON Response ----
        return jsonify({
            "prediction": label,
            "confidence": round(phishing_prob, 2)
        })

    except Exception as e:
        print("❌ Backend Error:", e)
        return jsonify({"error": str(e)}), 500


# =========================
# Run Server
# =========================
if __name__ == "__main__":
    print("🚀 Starting Flask server...")
    app.run(host="127.0.0.1", port=5000, debug=True)
