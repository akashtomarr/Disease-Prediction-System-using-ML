# 🩺 SmartMed: AI-Powered Disease Prediction System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.0-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0-red.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **SmartMed** is an advanced AI-powered disease risk prediction system that uses machine learning to analyze symptoms and provide personalized health insights. Built for academic and research purposes, it demonstrates the practical application of AI in healthcare.

## ✨ Features

### 🤖 AI & Machine Learning
- **Random Forest Algorithm**: State-of-the-art ensemble learning for accurate predictions
- **Real-time Predictions**: Instant disease risk assessment with confidence scores
- **Feature Importance Analysis**: Understand which symptoms contribute most to predictions
- **Cross-validation**: Robust model evaluation with k-fold cross-validation

### 🎨 User Interfaces
- **Modern Web Interface**: Beautiful Flask-based web application with responsive design
- **Interactive Dashboard**: Streamlit app with tabs, charts, and real-time analytics
- **Mobile-Friendly**: Responsive design that works on all devices
- **Dark Theme**: Professional dark UI with smooth animations

### 📊 Analytics & Visualization
- **Confusion Matrix Heatmaps**: Visual model performance analysis
- **Feature Importance Plots**: Interactive charts showing symptom relevance
- **Class Distribution Charts**: Dataset balance visualization
- **Performance Metrics**: Comprehensive accuracy, precision, recall, and F1-scores

### 🛠️ Developer Tools
- **Automated Training**: Command-line script with customizable parameters
- **Model Serialization**: Efficient model saving and loading
- **API Endpoints**: RESTful API for integration
- **Health Monitoring**: System status and model availability checks

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/smartmed.git
   cd smartmed
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare data:**
   Place your training dataset as `data/dataset.csv` with:
   - One column named `disease` (target variable)
   - Other columns as binary/numeric symptom features

### Training the Model

Train the AI model using the enhanced training script:

```bash
# Basic training
python train_model.py

# Advanced training with exploration and plots
python train_model.py --explore --save_plots --cv_folds 10

# Custom parameters
python train_model.py --n_estimators 300 --max_depth 15 --test_size 0.3
```

### Running the Applications

#### Quick Start with Runner Script
```bash
# Check requirements
python run.py check

# Train the model
python run.py train

# Run Flask web application
python run.py flask

# Run Streamlit dashboard
python run.py streamlit
```

#### Manual Execution
```bash
# Flask Web Application
python app.py

# Streamlit Dashboard
streamlit run streamlit_app.py

# Model Training
python train_model.py
```

#### Docker Deployment
```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build and run manually
docker build -t smartmed .
docker run -p 5000:5000 -v $(pwd)/model:/app/model -v $(pwd)/data:/app/data smartmed

# Production deployment with nginx
docker-compose --profile production up --build
```

## 📁 Project Structure

```
smartmed/
├── app.py                 # Flask web application
├── streamlit_app.py       # Streamlit dashboard
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── data/
│   └── dataset.csv        # Training dataset
├── model/
│   ├── disease_model.pkl  # Trained model
│   └── features.npy       # Feature names
├── templates/
│   └── index.html         # Flask HTML template
└── plots/                 # Generated visualizations
    ├── class_distribution.png
    ├── confusion_matrix.png
    └── feature_importance.png
```

## 🎯 Usage Examples

### Web Interface
1. Open http://localhost:5000
2. Login with default credentials (admin/password)
3. Select symptoms from the comprehensive list
4. Click "Run Prediction" to get instant results
5. View confidence scores and risk assessments

### API Usage
```python
import requests

# Health check
response = requests.get("http://localhost:5000/health")
print(response.json())

# Make prediction (requires form data)
# POST to / with symptom data
```

### Command Line Training
```bash
# Full analysis with plots
python train_model.py --explore --save_plots --cv_folds 5 --n_estimators 200

# Quick training
python train_model.py --n_estimators 100
```

## 🔧 API Reference

### REST API Endpoints

#### GET `/`
Main prediction interface (HTML)

#### GET `/health`
System health check
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

#### POST `/api/predict`
Make disease prediction
- **Input:**
```json
{
  "symptoms": ["fever", "cough", "fatigue"]
}
```
- **Output:**
```json
{
  "prediction": "Common Cold",
  "confidence": 87.5,
  "status": "success"
}
```

#### GET `/api/features`
Get available symptoms/features
```json
{
  "features": ["fever", "cough", "fatigue", ...],
  "count": 25
}
```

#### GET `/api/model-info`
Get model information
```json
{
  "algorithm": "Random Forest",
  "n_estimators": 200,
  "n_features": 25,
  "classes": ["Common Cold", "Flu", "COVID-19", ...],
  "status": "loaded"
}
```

### JavaScript API Usage
```javascript
// Make prediction
fetch('/api/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ symptoms: ['fever', 'cough'] })
})
.then(response => response.json())
.then(data => console.log(data));

// Get features
fetch('/api/features')
.then(response => response.json())
.then(data => console.log(data.features));
```

## 📊 Model Performance

The system uses Random Forest with the following typical performance:

- **Accuracy**: 85-95% (depends on dataset quality)
- **Cross-validation Score**: Robust evaluation across folds
- **Feature Importance**: Identifies key symptoms automatically
- **Real-time Processing**: Sub-second prediction times

## 🎨 Interface Screenshots

### Flask Web Application
- Modern login page with floating animations
- Interactive symptom selection
- Real-time prediction results
- Professional medical disclaimer

### Streamlit Dashboard
- Tabbed interface (Home, Predict, Train, Analyze)
- Interactive charts and visualizations
- Model training controls
- Feature importance analysis

## 🔬 Technical Details

### Algorithm
- **Random Forest Classifier** with 200 estimators
- **Ensemble Learning** for improved accuracy
- **Feature Selection** based on importance scores
- **Stratified Sampling** for balanced training

### Data Processing
- **Binary Feature Encoding** for symptoms
- **Missing Value Handling** with warnings
- **Class Balance Analysis** and visualization
- **Adaptive Test Splitting** for small datasets

### Performance Optimizations
- **Model Caching** for faster loading
- **Parallel Processing** during training
- **Efficient Serialization** with joblib
- **Memory Management** for large datasets

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add docstrings to functions
- Write tests for new features
- Update documentation

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Medical Disclaimer

**IMPORTANT:** This system is developed for academic and research purposes only. It provides preliminary risk estimation and should NOT replace professional medical diagnosis, treatment, or advice. Always consult qualified healthcare providers for any health-related decisions. The developers are not responsible for any consequences arising from the use of this system.

## 🙏 Acknowledgments

- Built with ❤️ for the B.Tech project on "Disease Prediction System Using ML"
- Inspired by IEEE-style academic demonstrations
- Uses scikit-learn, Flask, and Streamlit frameworks

## 📞 Support

For questions or support:
- Open an issue on GitHub
- Check the documentation
- Review the code comments

---

**Made with ❤️ by the SmartMed Team** | **Academic Year 2024-2025**</content>
<parameter name="filePath">c:\Users\ReeyanshChaurasiya\Desktop\disease prediction system using ml\README.md