from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import numpy as np
import re
from urllib.parse import urlparse

app = Flask(__name__)

# Load the model
try:
    model = pickle.load(open("phishing_model.pkl", "rb"))
    # Automatically get the feature names the model was trained on
    feature_names = model.feature_names_in_
except Exception as e:
    print(f"Error loading model: {e}")

def extract_features(url):
    parsed_url = urlparse(url)
    hostname = parsed_url.netloc
    
    # Ye wo features hain jo training mein ahem thay
    features_dict = {
        "length_url": len(url),
        "length_hostname": len(hostname),
        "nb_dots": url.count("."),
        "nb_hyphens": url.count("-"),
        "nb_slash": url.count("/"),
        "nb_www": 1 if "www" in url.lower() else 0,
        "nb_com": 1 if ".com" in url.lower() else 0,
        "https_token": 1 if url.startswith("https") else 0,
        "prefix_suffix": 1 if "-" in hostname else 0,
        "nb_subdomains": hostname.count(".") - (1 if "www" in hostname else 0),
    }
    
    # Baki 87 features ko training ke average values ya 0 se fill karein
    final_features = []
    for col in model.feature_names_in_:
        final_features.append(features_dict.get(col, 0))
    
    return np.array(final_features).reshape(1, -1)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        url = data.get("url", "")
        
        if not url:
            return jsonify({"error": "No URL provided"}), 400

        # Transform URL into features and predict
        features = extract_features(url)
        features_df = pd.DataFrame(features, columns=model.feature_names_in_) # Matches headers
        prediction = model.predict(features_df)[0]
        proba = model.predict_proba(features_df)[0]

        # 1 is Phishing, 0 is Legitimate
        result = "❌ Phishing Website" if prediction == 1 else "✅ Legitimate Website"
        confidence = round(max(proba) * 100, 2)

        return jsonify({
            "result": result,
            "confidence": f"{confidence}%"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Runs the server on http://127.0.0.1:5000
    app.run(debug=True)