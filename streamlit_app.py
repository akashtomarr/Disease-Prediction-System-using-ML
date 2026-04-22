import os
import numpy as np
import streamlit as st
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "disease_model.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "features.npy")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "dataset.csv")

# Set page config
st.set_page_config(
    page_title="SmartMed - Disease Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        text-align: center;
        margin-bottom: 1rem;
    }
    .card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURE_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    feature_names = np.load(FEATURE_PATH, allow_pickle=True)
    return model, feature_names

def train_and_save_model():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Please create data/dataset.csv first."
        )

    df = pd.read_csv(DATA_PATH)
    if "disease" not in df.columns:
        raise ValueError("CSV must contain a 'disease' column as target.")

    X = df.drop(columns=["disease"])
    y = df["disease"].astype(str)

    test_size = 0.2
    n_classes = y.nunique()
    n_samples = len(y)
    if int(round(n_samples * test_size)) < n_classes:
        test_size = min(0.5, max(test_size, (n_classes / n_samples) + 0.1))

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=None
        )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=False)
    cm = confusion_matrix(y_test, y_pred)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    np.save(FEATURE_PATH, X.columns.to_numpy())

    return acc, report, cm, model

def plot_confusion_matrix(cm, classes):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    return fig

def plot_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        indices = np.argsort(importance)[::-1]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=importance[indices][:20],  # Top 20 features
            y=[feature_names[i] for i in indices][:20],
            orientation='h',
            marker_color='lightblue'
        ))
        fig.update_layout(
            title="Top 20 Feature Importances",
            xaxis_title="Importance",
            yaxis_title="Features",
            height=600
        )
        return fig
    return None

def main():
    # Main title
    st.markdown('<h1 class="main-header">🩺 SmartMed</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="sub-header">AI-Powered Disease Risk Prediction System</h2>', unsafe_allow_html=True)
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "🔍 Predict", "🧠 Train Model", "📊 Analyze"])

    model, feature_names = load_model()

    with tab1:
        st.markdown("""
        <div class="card">
        <h3>Welcome to SmartMed! 🎉</h3>
        <p>SmartMed is an advanced AI-powered disease prediction system that uses machine learning to analyze symptoms and provide preliminary health risk assessments. Our Random Forest model offers accurate predictions to support early disease detection.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="metric-card"><h4>🤖 AI Technology</h4><p>Powered by Random Forest ML</p></div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="metric-card"><h4>📊 Data-Driven</h4><p>Trained on comprehensive medical datasets</p></div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="metric-card"><h4>⚡ Fast Results</h4><p>Instant predictions with confidence scores</p></div>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="card">
        <h4>🚀 How It Works</h4>
        <ol>
        <li><strong>Select Symptoms:</strong> Choose from our comprehensive list of symptoms and health features.</li>
        <li><strong>AI Analysis:</strong> Our trained model analyzes your input using advanced machine learning algorithms.</li>
        <li><strong>Get Results:</strong> Receive instant predictions with confidence scores and risk assessments.</li>
        <li><strong>Consult Professional:</strong> Use this as a preliminary screening tool and consult healthcare providers for diagnosis.</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        if model is None or feature_names is None:
            st.warning("No trained model found. Please go to the 'Train Model' tab to train the model first.")
        else:
            col_input, col_output = st.columns([1.4, 1])

            with col_input:
                st.subheader("🔍 Symptom Selection")
                st.markdown("Select the symptoms you're experiencing:")
                
                all_symptoms = [str(s) for s in feature_names]
                selected = st.multiselect(
                    "",
                    options=all_symptoms,
                    default=[],
                    help="Choose all symptoms that apply to get the most accurate prediction."
                )
                
                if st.button("🚀 Run Prediction", type="primary", use_container_width=True):
                    if not selected:
                        st.warning("Please select at least one symptom.")
                    else:
                        with st.spinner("Analyzing symptoms..."):
                            x = np.zeros(len(feature_names))
                            for i, feat in enumerate(feature_names):
                                if str(feat) in selected:
                                    x[i] = 1

                            pred = model.predict([x])[0]
                            if hasattr(model, "predict_proba"):
                                proba = float(np.max(model.predict_proba([x])[0]))
                            else:
                                proba = None

                        st.success(f"**Predicted Condition:** {pred}")
                        if proba is not None:
                            st.progress(proba)
                            st.metric("Confidence Score", f"{proba * 100:.1f}%")
                        
                        # Show selected symptoms
                        with st.expander("📋 Selected Symptoms"):
                            st.write(", ".join(selected))
                        
                        st.balloons()

            with col_output:
                st.subheader("📈 Prediction Insights")
                if 'pred' in locals():
                    st.info("Prediction completed! Check the results on the left.")
                else:
                    st.info("Enter symptoms and run prediction to see insights here.")
                
                st.markdown("""
                <div class="card">
                <h5>💡 Understanding Your Results</h5>
                <ul>
                <li><strong>Prediction:</strong> The most likely condition based on selected symptoms</li>
                <li><strong>Confidence:</strong> How sure the model is about this prediction</li>
                <li><strong>Disclaimer:</strong> This is not a medical diagnosis</li>
                </ul>
                </div>
                """, unsafe_allow_html=True)

    with tab3:
        st.subheader("🧠 Model Training")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.write("**Dataset Status:**")
            if os.path.exists(DATA_PATH):
                df = pd.read_csv(DATA_PATH)
                st.success(f"✅ Dataset loaded: {len(df)} samples, {len(df.columns)-1} features")
                st.write(f"**Target classes:** {df['disease'].nunique()}")
            else:
                st.error("❌ Dataset not found")
            
            if st.button("🚀 Train Model", type="primary", use_container_width=True):
                try:
                    with st.spinner("Training Random Forest model... This may take a few minutes."):
                        acc, report, cm, trained_model = train_and_save_model()
                    st.success(f"🎉 Training complete! Test Accuracy: {acc * 100:.2f}%")
                    st.session_state["last_train_acc"] = acc
                    st.session_state["last_train_report"] = report
                    st.session_state["last_train_cm"] = cm
                    st.session_state["trained_model"] = trained_model
                    load_model.clear()
                    model, feature_names = load_model()
                    st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {str(e)}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            if "last_train_acc" in st.session_state:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Model Accuracy", f"{st.session_state['last_train_acc'] * 100:.2f}%")
                st.markdown('</div>', unsafe_allow_html=True)
                
                with st.expander("📊 Detailed Metrics"):
                    st.code(st.session_state["last_train_report"])
                
                with st.expander("🔍 Confusion Matrix"):
                    cm = st.session_state["last_train_cm"]
                    fig = plot_confusion_matrix(cm, st.session_state.get("trained_model", model).classes_)
                    st.pyplot(fig)

    with tab4:
        st.subheader("📊 Model Analysis")
        
        if "trained_model" in st.session_state or model:
            analysis_model = st.session_state.get("trained_model", model)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.write("**Model Information:**")
                st.write(f"- Algorithm: Random Forest")
                st.write(f"- Estimators: {analysis_model.n_estimators}")
                st.write(f"- Max Depth: {analysis_model.max_depth}")
                st.write(f"- Classes: {len(analysis_model.classes_)}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                if "last_train_acc" in st.session_state:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=st.session_state["last_train_acc"] * 100,
                        title={'text': "Model Accuracy"},
                        gauge={'axis': {'range': [0, 100]},
                               'bar': {'color': "darkblue"},
                               'steps': [
                                   {'range': [0, 50], 'color': "lightgray"},
                                   {'range': [50, 80], 'color': "gray"},
                                   {'range': [80, 100], 'color': "lightblue"}]}
                    ))
                    st.plotly_chart(fig)
            
            st.subheader("🎯 Feature Importance")
            if feature_names is not None:
                fig = plot_feature_importance(analysis_model, feature_names)
                if fig:
                    st.plotly_chart(fig)
                else:
                    st.info("Feature importance not available for this model.")
        else:
            st.info("Train a model first to see analysis.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: gray;">
    <p>⚠️ <strong>Medical Disclaimer:</strong> This system is a research prototype for academic purposes. It provides preliminary risk estimation only and does not replace professional medical diagnosis. Always consult qualified healthcare providers for any health-related decisions.</p>
    <p>Built with ❤️ using Streamlit and scikit-learn</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

