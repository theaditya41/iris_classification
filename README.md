# 🌸 Iris Classification - Frontend & Backend Integration

This project connects a Python machine learning backend with an interactive HTML/JavaScript frontend.

## Architecture

- **Backend**: Flask server (`server.py`) with scikit-learn ML models
- **Frontend**: Interactive HTML dashboard (`iris.html`)
- **Notebook**: Detailed analysis & exploration (`iris_classification.ipynb`)
- **Dataset**: UCI Iris dataset (150 samples, 4 features, 3 classes)

## Quick Start

### 1. **Install Dependencies**
```powershell
pip install -r requirements.txt
```

### 2. **Start the Server**
```powershell
python server.py
```

You'll see:
```
🌸 Iris Classification Server
==================================================
📊 Starting Flask server...
🌐 Open http://localhost:5000 in your browser
==================================================
```

### 3. **Open the Dashboard**
Visit: **http://localhost:5000** in your web browser

---

## Features

### 🎯 **Dataset Tab**
- View all 150 iris samples
- Filter by species
- See basic statistics
- View feature distributions

### 📊 **Visualize Tab**
- Scatter plots of features
- Bar charts comparing species
- Feature distributions

### 🤖 **Train Model Tab**
- Choose algorithm: KNN, Decision Tree, SVM, Logistic Regression, Random Forest
- Configure hyperparameters:
  - K-neighbors (1-15)
  - Tree depth (1-10)
  - Test/train split (10-40%)
  - Random seed
- Train in real-time
- View confusion matrix & accuracy

### 🔮 **Predict Tab**
- Enter iris measurements
- Get instant predictions
- View prediction probabilities
- Try example samples

---

## API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Serve HTML dashboard |
| `/api/data` | GET | Get iris dataset |
| `/api/statistics` | GET | Get descriptive statistics |
| `/api/train` | POST | Train model with parameters |
| `/api/predict` | POST | Make prediction on new sample |
| `/api/correlations` | GET | Get feature correlations |

### Example: Train Model
```bash
curl -X POST http://localhost:5000/api/train \
  -H "Content-Type: application/json" \
  -d '{
    "algorithm": "knn",
    "test_split": 20,
    "k": 5,
    "random_seed": 42
  }'
```

### Example: Make Prediction
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

---

## File Structure

```
iris_classification/
├── server.py                    # Flask backend
├── iris.html                    # Interactive dashboard
├── iris_classification.ipynb    # Detailed analysis
├── Iris.csv                     # Dataset
├── requirements.txt             # Dependencies
└── venv/                        # Virtual environment
```

---

## Models Available

1. **K-Nearest Neighbors** (KNN)
   - Fast, intuitive, non-parametric
   - Accuracy: ~97%

2. **Decision Tree**
   - Interpretable, handles non-linearity
   - Accuracy: ~93%

3. **Support Vector Machine** (SVM)
   - Powerful for complex boundaries
   - Accuracy: ~97%

4. **Logistic Regression**
   - Simple, probabilistic
   - Accuracy: ~90%

5. **Random Forest**
   - Ensemble method, robust
   - Accuracy: ~96%

---

## Files Connected

- **HTML** → **Server** → **Notebook**
  - Frontend calls API endpoints
  - Backend uses scikit-learn (same as notebook)
  - Notebook reference available in dashboard header

- **Notebook** → **Server** → **HTML**
  - Link to dashboard in notebook
  - Notebook remains for detailed analysis

---

## Development

- Modify `server.py` to add more algorithms or endpoints
- Modify `iris.html` to change UI/UX
- Run notebook cells for deeper analysis
- Update `requirements.txt` if adding packages

---

## Troubleshooting

**Port 5000 already in use?**
```powershell
# Change port in server.py line 139:
app.run(debug=True, port=5001, use_reloader=False)
```

**CORS errors?**
```powershell
pip install flask-cors
# Then add to server.py:
# from flask_cors import CORS
# CORS(app)
```

---

**Happy Learning! 🌺**
