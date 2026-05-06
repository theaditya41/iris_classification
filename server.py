"""
Flask server connecting Iris Classification HTML frontend with ML backend
Run: python server.py
Then open: http://localhost:5000
"""

from flask import Flask, jsonify, request, send_file
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import pandas as pd
import numpy as np
import json

app = Flask(__name__)

# Load iris data once
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Global variables for trained models
trained_model = None
X_test = None
y_test = None
scaler = StandardScaler()

# ============ ROUTES ============

@app.route('/')
def index():
    """Serve the HTML dashboard"""
    return send_file('iris.html')

@app.route('/api/data', methods=['GET'])
def get_data():
    """Get iris dataset as JSON"""
    data = df.to_dict('records')
    return jsonify({
        'data': data,
        'shape': df.shape,
        'species': list(iris.target_names),
        'features': list(iris.feature_names)
    })

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get descriptive statistics"""
    stats = df.describe().to_dict()
    species_count = df['species'].value_counts().to_dict()
    
    return jsonify({
        'stats': stats,
        'species_count': species_count,
        'total_samples': len(df),
        'features_count': len(iris.feature_names)
    })

@app.route('/api/train', methods=['POST'])
def train():
    """Train model with specified parameters"""
    global trained_model, X_test, y_test, scaler
    
    params = request.json
    algo = params.get('algorithm', 'knn')
    test_split = params.get('test_split', 20) / 100
    k = params.get('k', 5)
    max_depth = params.get('max_depth', 3)
    random_seed = params.get('random_seed', 42)
    
    # Prepare data
    X = iris.data
    y = iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, random_state=random_seed, stratify=y
    )
    
    # Scale features
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    if algo == 'knn':
        trained_model = KNeighborsClassifier(n_neighbors=k)
    elif algo == 'dt':
        trained_model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_seed)
    elif algo == 'svm':
        trained_model = SVC(kernel='rbf', probability=True, random_state=random_seed)
    elif algo == 'lr':
        trained_model = LogisticRegression(max_iter=200, random_state=random_seed)
    elif algo == 'rf':
        trained_model = RandomForestClassifier(n_estimators=100, random_state=random_seed)
    
    trained_model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = trained_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(trained_model, X_train_scaled, y_train, cv=5)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    return jsonify({
        'accuracy': float(accuracy),
        'cv_mean': float(cv_scores.mean()),
        'cv_std': float(cv_scores.std()),
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'confusion_matrix': cm.tolist(),
        'species': list(iris.target_names)
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make prediction on new sample"""
    if trained_model is None:
        return jsonify({'error': 'Model not trained yet'}), 400
    
    data = request.json
    sample = np.array([[
        data['sepal_length'],
        data['sepal_width'],
        data['petal_length'],
        data['petal_width']
    ]])
    
    sample_scaled = scaler.transform(sample)
    
    # Predict
    prediction = trained_model.predict(sample_scaled)[0]
    
    # Get probabilities if available
    if hasattr(trained_model, 'predict_proba'):
        probabilities = trained_model.predict_proba(sample_scaled)[0]
    else:
        # For SVM without probability
        probabilities = None
    
    species_name = iris.target_names[prediction]
    
    return jsonify({
        'prediction': species_name,
        'class_index': int(prediction),
        'probabilities': probabilities.tolist() if probabilities is not None else None,
        'species': list(iris.target_names)
    })

@app.route('/api/correlations', methods=['GET'])
def get_correlations():
    """Get feature correlations"""
    corr_matrix = df.iloc[:, :-1].corr()
    return jsonify({
        'correlations': corr_matrix.to_dict(),
        'features': list(iris.feature_names)
    })

# ============ ERROR HANDLING ============

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Server error'}), 500

# ============ RUN ============

if __name__ == '__main__':
    print("🌸 Iris Classification Server")
    print("=" * 50)
    print("📊 Starting Flask server...")
    print("🌐 Open http://localhost:5000 in your browser")
    print("=" * 50)
    app.run(debug=True, port=5000, use_reloader=False)
