from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load model artifacts
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
COLUMNS_PATH = os.path.join(os.path.dirname(__file__), 'columns.pkl')
ENCODER_PATH = os.path.join(os.path.dirname(__file__), 'label_encoder.pkl')

model = joblib.load(MODEL_PATH)
columns = joblib.load(COLUMNS_PATH)
le = joblib.load(ENCODER_PATH)

print(f"✅ Model loaded | Features: {len(columns)} | Classes: {le.classes_}")


@app.route('/')
def index():
    return render_template('index.html', features=columns)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts JSON: { "features": { "col_name": value, ... } }
    OR form data from the dashboard.
    Returns: { "label": "BENIGN"/"DDoS", "confidence": 0.99, "is_attack": false }
    """
    try:
        data = request.get_json(force=True)
        input_features = data.get('features', {})

        # Build input row aligned to training columns
        row = []
        for col in columns:
            val = input_features.get(col, 0)
            try:
                val = float(val)
            except (ValueError, TypeError):
                val = 0.0
            # Replace inf/nan
            if not np.isfinite(val):
                val = 0.0
            row.append(val)

        X_input = np.array([row])
        pred_idx = model.predict(X_input)[0]
        pred_label = le.inverse_transform([pred_idx])[0]
        confidence = float(model.predict_proba(X_input)[0][pred_idx])
        is_attack = pred_label != 'BENIGN'

        return jsonify({
            'label': pred_label,
            'confidence': round(confidence * 100, 2),
            'is_attack': is_attack,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    """
    Accepts a CSV file upload and returns predictions for all rows.
    """
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file uploaded'}), 400

        file = request.files['file']
        df = pd.read_csv(file)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df = df.fillna(0)

        # Align columns
        available = [c for c in columns if c in df.columns]
        X = pd.DataFrame(0.0, index=df.index, columns=columns)
        X[available] = df[available].astype(float)

        preds_idx = model.predict(X)
        preds_labels = le.inverse_transform(preds_idx)
        probs = model.predict_proba(X)

        results = []
        for i, (label, prob_row) in enumerate(zip(preds_labels, probs)):
            conf = float(prob_row[preds_idx[i]])
            results.append({
                'row': i + 1,
                'label': label,
                'confidence': round(conf * 100, 2),
                'is_attack': label != 'BENIGN'
            })

        attack_count = sum(1 for r in results if r['is_attack'])
        return jsonify({
            'status': 'success',
            'total': len(results),
            'attack_count': attack_count,
            'benign_count': len(results) - attack_count,
            'results': results[:100]  # return max 100 rows in response
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


@app.route('/api/sample', methods=['GET'])
def sample():
    """Return example feature values for testing."""
    sample_benign = {
        ' Destination Port': 443, ' Flow Duration': 5000000,
        ' Total Fwd Packets': 10, ' Total Backward Packets': 8,
        'Total Length of Fwd Packets': 5000, ' Total Length of Bwd Packets': 3000,
        'Flow Bytes/s': 1600.0, ' Flow Packets/s': 3.6,
        ' Flow IAT Mean': 500000, ' SYN Flag Count': 1, ' ACK Flag Count': 8,
    }
    sample_ddos = {
        ' Destination Port': 80, ' Flow Duration': 100,
        ' Total Fwd Packets': 500, ' Total Backward Packets': 0,
        'Total Length of Fwd Packets': 30000, ' Total Length of Bwd Packets': 0,
        'Flow Bytes/s': 300000000.0, ' Flow Packets/s': 5000000.0,
        ' Flow IAT Mean': 0.2, ' SYN Flag Count': 500, ' ACK Flag Count': 0,
    }
    return jsonify({'benign_example': sample_benign, 'ddos_example': sample_ddos})


if __name__ == '__main__':
    print("\n🚀 Network Intrusion Detection System")
    print("   Buka browser: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
