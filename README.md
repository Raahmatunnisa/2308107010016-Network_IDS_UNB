# 🔐 Network Intrusion Detection – UNB CICIDS

## Struktur File
```
project/
├── Network_Intrusion_Detection_UNB.ipynb  ← Notebook utama
├── app.py                                  ← Flask API server
├── templates/
│   └── index.html                          ← Dashboard web
├── model.pkl                               ← Trained model (generate dari notebook)
├── columns.pkl                             ← Feature columns order
├── label_encoder.pkl                       ← Label encoder
├── requirements.txt
└── Friday.csv                              ← Dataset (letakkan di sini)
```

## Cara Pakai

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Jalankan Notebook
Buka `Network_Intrusion_Detection_UNB.ipynb` di Jupyter.  
Jalankan semua cell → akan generate `model.pkl`, `columns.pkl`, `label_encoder.pkl`.

### 3. Jalankan Flask Server
```bash
python app.py
```
Buka browser: **http://127.0.0.1:5000**

## API Endpoints
| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| GET | `/` | Dashboard web |
| POST | `/predict` | Prediksi satu flow (JSON) |
| POST | `/predict_csv` | Batch prediksi (file CSV) |
| GET | `/api/sample` | Contoh data input |

## Model Performance
- **Accuracy**: 99.99%
- **ROC-AUC**: ~1.00
- **Algorithm**: Random Forest (100 trees)
- **Classes**: BENIGN, DDoS
