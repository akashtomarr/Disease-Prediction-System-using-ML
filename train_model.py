import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
import argparse
import time
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def print_banner():
    """Print a creative banner for the training script."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                    🧠 SMARTMED TRAINER                      ║
    ║              Disease Prediction Model Training              ║
    ║                                                              ║
    ║  🚀 Advanced ML Training with Random Forest Algorithm       ║
    ║  📊 Comprehensive Evaluation & Visualization                ║
    ║  💾 Automatic Model Saving & Feature Export                 ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def load_and_explore_data(data_path):
    """Load dataset and perform exploratory data analysis."""
    print("📂 Loading dataset...")
    df = pd.read_csv(data_path)

    print(f"✅ Dataset loaded successfully!")
    print(f"   📊 Shape: {df.shape[0]} samples, {df.shape[1]} features")
    print(f"   🎯 Target classes: {df['disease'].nunique()}")
    print(f"   📈 Class distribution:")
    for cls, count in df['disease'].value_counts().items():
        print(f"      {cls}: {count} samples")

    # Check for missing values
    missing = df.isnull().sum().sum()
    if missing > 0:
        print(f"⚠️  Warning: {missing} missing values found")
    else:
        print("✅ No missing values detected")

    return df

def plot_class_distribution(y, save_path=None):
    """Plot class distribution."""
    plt.figure(figsize=(10, 6))
    y.value_counts().plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title('Disease Class Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Disease Class', fontsize=12)
    plt.ylabel('Number of Samples', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Class distribution plot saved to {save_path}")
    plt.show()

def plot_confusion_matrix_heatmap(cm, classes, save_path=None):
    """Plot confusion matrix as heatmap."""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Number of Predictions'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Confusion matrix plot saved to {save_path}")
    plt.show()

def plot_feature_importance(model, feature_names, top_n=20, save_path=None):
    """Plot feature importance."""
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        indices = np.argsort(importance)[::-1][:top_n]

        plt.figure(figsize=(12, 8))
        plt.barh(range(len(indices)), importance[indices], color='lightcoral', edgecolor='black')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Feature Importance', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.title(f'Top {top_n} Feature Importances', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Feature importance plot saved to {save_path}")
        plt.show()
    else:
        print("⚠️  Feature importance not available for this model")

def train_model(X_train, y_train, n_estimators=200, max_depth=None, random_state=42):
    """Train the Random Forest model with progress indication."""
    print(f"🔧 Training Random Forest with {n_estimators} estimators...")

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        verbose=1  # Show progress
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    print(".2f"    return model, training_time

def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model."""
    print("🔍 Evaluating model performance...")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print("
📊 EVALUATION RESULTS:"    print("=" * 50)
    print(".2f"    print(f"🎯 Precision (weighted): {report['weighted avg']['precision']:.3f}")
    print(f"🎯 Recall (weighted): {report['weighted avg']['recall']:.3f}")
    print(f"🎯 F1-Score (weighted): {report['weighted avg']['f1-score']:.3f}")

    return acc, report, cm, y_pred

def save_model_and_artifacts(model, feature_names, model_dir, training_info):
    """Save model, features, and training information."""
    print("💾 Saving model and artifacts...")

    os.makedirs(model_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(model_dir, "disease_model.pkl")
    joblib.dump(model, model_path)

    # Save features
    features_path = os.path.join(model_dir, "features.npy")
    np.save(features_path, feature_names)

    # Save training info
    info_path = os.path.join(model_dir, "training_info.json")
    with open(info_path, 'w') as f:
        json.dump(training_info, f, indent=2, default=str)

    print("✅ Model saved to:", model_path)
    print("✅ Features saved to:", features_path)
    print("✅ Training info saved to:", info_path)

def main():
    parser = argparse.ArgumentParser(description="Train SmartMed Disease Prediction Model")
    parser.add_argument("--n_estimators", type=int, default=200, help="Number of trees in Random Forest")
    parser.add_argument("--max_depth", type=int, default=None, help="Maximum depth of trees")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set size")
    parser.add_argument("--cv_folds", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--save_plots", action="store_true", help="Save plots to disk")
    parser.add_argument("--explore", action="store_true", help="Perform exploratory data analysis")

    args = parser.parse_args()

    print_banner()

    # File paths
    data_path = os.path.join(os.path.dirname(__file__), "data", "dataset.csv")
    model_dir = os.path.join(os.path.dirname(__file__), "model")
    plots_dir = os.path.join(os.path.dirname(__file__), "plots")

    if args.save_plots:
        os.makedirs(plots_dir, exist_ok=True)

    # Load and explore data
    df = load_and_explore_data(data_path)

    if args.explore:
        print("\n🔬 EXPLORATORY DATA ANALYSIS:")
        print("-" * 40)
        plot_class_distribution(df['disease'], os.path.join(plots_dir, 'class_distribution.png') if args.save_plots else None)

        print("📈 Dataset Statistics:")
        print(df.describe())

    # Prepare data
    print("\n🔄 Preparing data for training...")
    X = df.drop(columns=["disease"])
    y = df["disease"].astype(str)

    feature_names = X.columns.to_numpy()

    # Handle class imbalance info
    print(f"📊 Feature matrix shape: {X.shape}")
    print(f"🎯 Number of classes: {y.nunique()}")

    # Adaptive test size
    test_size = args.test_size
    n_classes = y.nunique()
    n_samples = len(y)
    if int(round(n_samples * test_size)) < n_classes:
        test_size = min(0.5, max(test_size, (n_classes / n_samples) + 0.1))
        print(f"⚠️  Adjusted test_size to {test_size:.2f} to ensure all classes in test set")

    # Split data
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        print("✅ Stratified split successful")
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=None
        )
        print("⚠️  Fell back to non-stratified split")

    print(f"📊 Train set: {X_train.shape[0]} samples")
    print(f"📊 Test set: {X_test.shape[0]} samples")

    # Cross-validation
    print(f"\n🔄 Performing {args.cv_folds}-fold cross-validation...")
    cv_scores = cross_val_score(
        RandomForestClassifier(n_estimators=args.n_estimators, random_state=42),
        X_train, y_train, cv=args.cv_folds, scoring='accuracy'
    )
    print(".3f"
    # Train model
    model, training_time = train_model(X_train, y_train, args.n_estimators, args.max_depth)

    # Evaluate
    acc, report, cm, y_pred = evaluate_model(model, X_test, y_test)

    # Visualize results
    print("\n📊 VISUALIZATIONS:")
    print("-" * 20)
    plot_confusion_matrix_heatmap(cm, model.classes_, os.path.join(plots_dir, 'confusion_matrix.png') if args.save_plots else None)
    plot_feature_importance(model, feature_names, save_path=os.path.join(plots_dir, 'feature_importance.png') if args.save_plots else None)

    # Prepare training info
    training_info = {
        "timestamp": datetime.now(),
        "dataset_info": {
            "total_samples": len(df),
            "n_features": len(feature_names),
            "n_classes": n_classes,
            "test_size": test_size
        },
        "model_params": {
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "random_state": 42
        },
        "performance": {
            "test_accuracy": acc,
            "cv_mean_accuracy": cv_scores.mean(),
            "cv_std_accuracy": cv_scores.std(),
            "training_time_seconds": training_time
        },
        "feature_names": feature_names.tolist()
    }

    # Save everything
    save_model_and_artifacts(model, feature_names, model_dir, training_info)

    print("\n🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    print("🚀 Your SmartMed model is ready for predictions!")
    print("💡 Run 'python app.py' to start the web interface")
    print("💡 Or use 'streamlit run streamlit_app.py' for the Streamlit demo")

if __name__ == "__main__":
    main()

