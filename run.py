#!/usr/bin/env python3
"""
SmartMed Runner Script
Run the SmartMed Disease Prediction System with different options.
"""

import os
import sys
import argparse
import subprocess

def run_flask():
    """Run the Flask web application."""
    print("🚀 Starting SmartMed Flask Application...")
    print("📱 Access at: http://localhost:5000")
    print("❌ Press Ctrl+C to stop")
    print("-" * 50)

    os.environ['FLASK_APP'] = 'app.py'
    os.environ['FLASK_ENV'] = 'development'

    try:
        subprocess.run([sys.executable, 'app.py'], check=True)
    except KeyboardInterrupt:
        print("\n👋 SmartMed Flask app stopped.")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running Flask app: {e}")

def run_streamlit():
    """Run the Streamlit dashboard."""
    print("🚀 Starting SmartMed Streamlit Dashboard...")
    print("📱 Access at: http://localhost:8501")
    print("❌ Press Ctrl+C to stop")
    print("-" * 50)

    try:
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'streamlit_app.py'], check=True)
    except KeyboardInterrupt:
        print("\n👋 SmartMed Streamlit dashboard stopped.")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running Streamlit app: {e}")

def train_model():
    """Run the model training script."""
    print("🧠 Starting SmartMed Model Training...")
    print("-" * 50)

    try:
        subprocess.run([sys.executable, 'train_model.py'], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error during training: {e}")

def check_requirements():
    """Check if all required packages are installed."""
    required_packages = [
        'flask', 'streamlit', 'scikit-learn', 'pandas', 'numpy',
        'joblib', 'matplotlib', 'seaborn', 'plotly'
    ]

    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print("❌ Missing required packages:")
        for pkg in missing_packages:
            print(f"   - {pkg}")
        print("\n💡 Install with: pip install -r requirements.txt")
        return False

    print("✅ All required packages are installed.")
    return True

def main():
    parser = argparse.ArgumentParser(
        description="SmartMed Disease Prediction System Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py flask      # Run Flask web app
  python run.py streamlit  # Run Streamlit dashboard
  python run.py train      # Train the model
  python run.py check      # Check requirements
        """
    )

    parser.add_argument(
        'command',
        choices=['flask', 'streamlit', 'train', 'check'],
        help='Command to run'
    )

    args = parser.parse_args()

    print("🩺 SmartMed - AI-Powered Disease Prediction System")
    print("=" * 55)

    if args.command == 'check':
        check_requirements()
    elif args.command == 'train':
        if check_requirements():
            train_model()
    elif args.command == 'flask':
        if check_requirements():
            run_flask()
    elif args.command == 'streamlit':
        if check_requirements():
            run_streamlit()

if __name__ == "__main__":
    main()