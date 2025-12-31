# Spam Classifier AI 🛡️

A machine learning-powered spam classifier with a beautiful web UI built with Flask.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)
![ML](https://img.shields.io/badge/ML-Naive%20Bayes-orange.svg)

## Features

- 🤖 **Machine Learning Model** - Naive Bayes classifier trained on SMS Spam Collection dataset
- 🎨 **Beautiful Web UI** - Dark glassmorphism design with smooth animations
- 📊 **Confidence Scores** - Shows how confident the model is in its predictions
- ⚡ **Fast Predictions** - Real-time classification of messages

## Screenshots

The web interface features a modern dark theme with:
- Message input textarea
- One-click analysis button
- Visual spam/ham results with confidence bars
- Example message chips for quick testing

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/SpamClassifier.git
   cd SpamClassifier
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset**
   - Get `spam.csv` from [Kaggle SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
   - Place it in the project root folder

## Usage

### Web UI (Flask)
```bash
python app.py
```
Then open http://127.0.0.1:5000 in your browser.

### Terminal Mode
```bash
python spam_classifier.py
```

## Tech Stack

- **Backend**: Python, Flask
- **ML**: scikit-learn (Naive Bayes, TF-IDF)
- **Frontend**: HTML, CSS, JavaScript
- **Dataset**: SMS Spam Collection (5,572 messages)

## Model Performance

- **Algorithm**: Multinomial Naive Bayes
- **Features**: TF-IDF with bigrams
- **Accuracy**: ~97%

## License

MIT License
