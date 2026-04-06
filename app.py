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
    """Return real row values from dataset — both verified 100% confidence."""

    # Real BENIGN row (index 0 dari Friday.csv) — confidence 100%
    sample_benign = {
        ' Destination Port': 54865, ' Flow Duration': 3,
        ' Total Fwd Packets': 2, ' Total Backward Packets': 0,
        'Total Length of Fwd Packets': 12, ' Total Length of Bwd Packets': 0,
        ' Fwd Packet Length Max': 6, ' Fwd Packet Length Min': 6,
        ' Fwd Packet Length Mean': 6.0, ' Fwd Packet Length Std': 0.0,
        'Bwd Packet Length Max': 0, ' Bwd Packet Length Min': 0,
        ' Bwd Packet Length Mean': 0.0, ' Bwd Packet Length Std': 0.0,
        'Flow Bytes/s': 4000000.0, ' Flow Packets/s': 666666.6667,
        ' Flow IAT Mean': 3.0, ' Flow IAT Std': 0.0,
        ' Flow IAT Max': 3, ' Flow IAT Min': 3,
        'Fwd IAT Total': 3, ' Fwd IAT Mean': 3.0,
        ' Fwd IAT Std': 0.0, ' Fwd IAT Max': 3, ' Fwd IAT Min': 3,
        'Bwd IAT Total': 0, ' Bwd IAT Mean': 0.0,
        ' Bwd IAT Std': 0.0, ' Bwd IAT Max': 0, ' Bwd IAT Min': 0,
        'Fwd PSH Flags': 0, ' Bwd PSH Flags': 0,
        ' Fwd URG Flags': 0, ' Bwd URG Flags': 0,
        ' Fwd Header Length': 40, ' Bwd Header Length': 0,
        'Fwd Packets/s': 666666.6667, ' Bwd Packets/s': 0.0,
        ' Min Packet Length': 6, ' Max Packet Length': 6,
        ' Packet Length Mean': 6.0, ' Packet Length Std': 0.0,
        ' Packet Length Variance': 0.0,
        'FIN Flag Count': 0, ' SYN Flag Count': 0, ' RST Flag Count': 0,
        ' PSH Flag Count': 0, ' ACK Flag Count': 1, ' URG Flag Count': 0,
        ' CWE Flag Count': 0, ' ECE Flag Count': 0,
        ' Down/Up Ratio': 0, ' Average Packet Size': 9.0,
        ' Avg Fwd Segment Size': 6.0, ' Avg Bwd Segment Size': 0.0,
        ' Fwd Header Length.1': 40,
        'Fwd Avg Bytes/Bulk': 0, ' Fwd Avg Packets/Bulk': 0, ' Fwd Avg Bulk Rate': 0,
        ' Bwd Avg Bytes/Bulk': 0, ' Bwd Avg Packets/Bulk': 0, 'Bwd Avg Bulk Rate': 0,
        'Subflow Fwd Packets': 2, ' Subflow Fwd Bytes': 12,
        ' Subflow Bwd Packets': 0, ' Subflow Bwd Bytes': 0,
        'Init_Win_bytes_forward': 33, ' Init_Win_bytes_backward': -1,
        ' act_data_pkt_fwd': 1, ' min_seg_size_forward': 20,
        'Active Mean': 0.0, ' Active Std': 0.0, ' Active Max': 0, ' Active Min': 0,
        'Idle Mean': 0.0, ' Idle Std': 0.0, ' Idle Max': 0, ' Idle Min': 0,
    }

    # Real DDoS row (index 18883 dari Friday.csv) — confidence 100%
    sample_ddos = {
        ' Destination Port': 80, ' Flow Duration': 1293792,
        ' Total Fwd Packets': 3, ' Total Backward Packets': 7,
        'Total Length of Fwd Packets': 26, ' Total Length of Bwd Packets': 11607,
        ' Fwd Packet Length Max': 20, ' Fwd Packet Length Min': 0,
        ' Fwd Packet Length Mean': 8.666666667, ' Fwd Packet Length Std': 10.26320288,
        'Bwd Packet Length Max': 5840, ' Bwd Packet Length Min': 0,
        ' Bwd Packet Length Mean': 1658.142857, ' Bwd Packet Length Std': 2137.29708,
        'Flow Bytes/s': 8991.398927, ' Flow Packets/s': 7.72921768,
        ' Flow IAT Mean': 143754.6667, ' Flow IAT Std': 430865.8067,
        ' Flow IAT Max': 1292730, ' Flow IAT Min': 2,
        'Fwd IAT Total': 747, ' Fwd IAT Mean': 373.5,
        ' Fwd IAT Std': 523.9661249, ' Fwd IAT Max': 744, ' Fwd IAT Min': 3,
        'Bwd IAT Total': 1293746, ' Bwd IAT Mean': 215624.3333,
        ' Bwd IAT Std': 527671.9348, ' Bwd IAT Max': 1292730, ' Bwd IAT Min': 2,
        'Fwd PSH Flags': 0, ' Bwd PSH Flags': 0,
        ' Fwd URG Flags': 0, ' Bwd URG Flags': 0,
        ' Fwd Header Length': 72, ' Bwd Header Length': 152,
        'Fwd Packets/s': 2.318765304, ' Bwd Packets/s': 5.410452376,
        ' Min Packet Length': 0, ' Max Packet Length': 5840,
        ' Packet Length Mean': 1057.545455, ' Packet Length Std': 1853.437529,
        ' Packet Length Variance': 3435230.673,
        'FIN Flag Count': 0, ' SYN Flag Count': 0, ' RST Flag Count': 0,
        ' PSH Flag Count': 1, ' ACK Flag Count': 0, ' URG Flag Count': 0,
        ' CWE Flag Count': 0, ' ECE Flag Count': 0,
        ' Down/Up Ratio': 2, ' Average Packet Size': 1163.3,
        ' Avg Fwd Segment Size': 8.666666667, ' Avg Bwd Segment Size': 1658.142857,
        ' Fwd Header Length.1': 72,
        'Fwd Avg Bytes/Bulk': 0, ' Fwd Avg Packets/Bulk': 0, ' Fwd Avg Bulk Rate': 0,
        ' Bwd Avg Bytes/Bulk': 0, ' Bwd Avg Packets/Bulk': 0, 'Bwd Avg Bulk Rate': 0,
        'Subflow Fwd Packets': 3, ' Subflow Fwd Bytes': 26,
        ' Subflow Bwd Packets': 7, ' Subflow Bwd Bytes': 11607,
        'Init_Win_bytes_forward': 8192, ' Init_Win_bytes_backward': 229,
        ' act_data_pkt_fwd': 2, ' min_seg_size_forward': 20,
        'Active Mean': 0.0, ' Active Std': 0.0, ' Active Max': 0, ' Active Min': 0,
        'Idle Mean': 0.0, ' Idle Std': 0.0, ' Idle Max': 0, ' Idle Min': 0,
    }

    return jsonify({'benign_example': sample_benign, 'ddos_example': sample_ddos})


if __name__ == '__main__':
    print("\n🚀 Network Intrusion Detection System")
    print("   Buka browser: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
