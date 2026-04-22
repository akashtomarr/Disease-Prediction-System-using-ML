from flask import Flask, render_template, request, jsonify
import joblib
import os
import numpy as np
import logging
from datetime import datetime

app = Flask(__name__)

# Configuration - using defaults for now
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "disease_model.pkl")
FEATURES_PATH = os.path.join(os.path.dirname(__file__), "model", "features.npy")
LOG_LEVEL = 'INFO'
LOG_FILE = os.path.join(os.path.dirname(__file__), "logs", "smartmed.log")
SECRET_KEY = 'dev-secret-key'

app.config['SECRET_KEY'] = SECRET_KEY

# Setup logging
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "disease_model.pkl")
FEATURES_PATH = os.path.join(os.path.dirname(__file__), "model", "features.npy")

# Global variables to hold loaded model and features
model = None
feature_names = None

def load_model_and_features():
    """Load the ML model and feature names at application startup."""
    global model, feature_names
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_PATH):
            model = joblib.load(MODEL_PATH)
            feature_names = np.load(FEATURES_PATH, allow_pickle=True)
            logger.info(f"Model and features loaded successfully from {MODEL_PATH}")
        else:
            logger.error(f"Model files not found: {MODEL_PATH}, {FEATURES_PATH}")
            model = None
            feature_names = []
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        model = None
        feature_names = []

# Load model at startup
load_model_and_features()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    proba = None
    selected_symptoms = []
    error = None

    if request.method == "POST":
        try:
            selected_symptoms = request.form.getlist("symptoms")
            if not model or not feature_names:
                error = "Model not loaded. Please check the model files."
                logger.error("Prediction attempted but model not available.")
            else:
                # Create input vector
                x = np.zeros(len(feature_names))
                for symptom in selected_symptoms:
                    if symptom in feature_names:
                        idx = list(feature_names).index(symptom)
                        x[idx] = 1

                pred = model.predict([x])[0]
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba([x])[0]
                    proba = round(max(probabilities) * 100, 2)  # Convert to percentage
                prediction = pred
                logger.info(f"Prediction made: {prediction} with probability {proba}% for symptoms: {selected_symptoms}")
        except Exception as e:
            error = "An error occurred during prediction. Please try again."
            logger.error(f"Prediction error: {e}")

    return render_template(
        "index.html",
        symptoms=feature_names if feature_names else [],
        prediction=prediction,
        proba=proba,
        selected_symptoms=selected_symptoms,
        error=error
    )

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for disease prediction."""
    try:
        data = request.get_json()
        if not data or 'symptoms' not in data:
            return jsonify({"error": "Missing symptoms data"}), 400

        selected_symptoms = data['symptoms']
        if not isinstance(selected_symptoms, list):
            return jsonify({"error": "Symptoms must be a list"}), 400

        if not model or not feature_names:
            return jsonify({"error": "Model not loaded"}), 500

        # Create input vector
        x = np.zeros(len(feature_names))
        for symptom in selected_symptoms:
            if symptom in feature_names:
                idx = list(feature_names).index(symptom)
                x[idx] = 1

        pred = model.predict([x])[0]
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([x])[0]
            proba = round(max(probabilities) * 100, 2)
        else:
            proba = None

        result = {
            "prediction": pred,
            "confidence": proba,
            "status": "success"
        }

        logger.info(f"API Prediction: {pred} with confidence {proba}% for symptoms: {selected_symptoms}")
        return jsonify(result)

    except Exception as e:
        logger.error(f"API prediction error: {e}")
        return jsonify({"error": "Prediction failed", "details": str(e)}), 500

@app.route("/api/features")
def api_features():
    """API endpoint to get available features/symptoms."""
    if not feature_names:
        return jsonify({"error": "Features not loaded"}), 500

    return jsonify({
        "features": feature_names.tolist(),
        "count": len(feature_names)
    })

@app.route("/api/model-info")
def api_model_info():
    """API endpoint for model information."""
    if not model:
        return jsonify({"error": "Model not loaded"}), 500

    info = {
        "algorithm": "Random Forest",
        "n_estimators": getattr(model, 'n_estimators', 'Unknown'),
        "n_features": len(feature_names) if feature_names else 0,
        "classes": model.classes_.tolist() if hasattr(model, 'classes_') else [],
        "status": "loaded"
    }
    return jsonify(info)

@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "model_loaded": model is not None})

# Load model at startup
load_model_and_features()

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)

