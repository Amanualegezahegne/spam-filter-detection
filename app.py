from flask import Flask, render_template, request, jsonify
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Global variables for model and vectorizer
model = None
vectorizer = None

def preprocess(text):
    """Preprocess text for classification"""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', 'httplink', text)
    text = re.sub(r'\d+', 'number', text)
    text = re.sub(r'[^\w\s!$£]', '', text)
    text = text.strip()
    return text

def train_model():
    """Train the spam classifier model"""
    global model, vectorizer
    
    # Load dataset
    df = pd.read_csv("spam.csv", encoding='latin-1')
    df = df[['v1','v2']]
    df.rename(columns={'v1':'label','v2':'message'}, inplace=True)
    df['label'] = df['label'].map({'ham':0,'spam':1})
    
    # Preprocess
    df['message'] = df['message'].apply(preprocess)
    
    # Vectorize
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        min_df=2,
        sublinear_tf=True
    )
    X = vectorizer.fit_transform(df['message'])
    y = df['label']
    
    # Train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train, y_train)
    
    # Calculate accuracy
    accuracy = model.score(X_test, y_test)
    print(f"Model trained! Accuracy: {accuracy:.2%}")
    return accuracy

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    message = data.get('message', '')
    
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    # Preprocess and predict
    clean_message = preprocess(message)
    message_vector = vectorizer.transform([clean_message])
    prediction = model.predict(message_vector)[0]
    proba = model.predict_proba(message_vector)[0]
    
    spam_confidence = float(proba[1] * 100)
    ham_confidence = float(proba[0] * 100)
    
    return jsonify({
        'is_spam': bool(prediction),
        'spam_confidence': spam_confidence,
        'ham_confidence': ham_confidence,
        'label': 'SPAM' if prediction else 'NOT SPAM'
    })

if __name__ == '__main__':
    print("Training spam classifier model...")
    train_model()
    print("\n🚀 Starting web server at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
