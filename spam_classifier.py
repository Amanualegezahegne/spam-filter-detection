import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# 1. Load SMS Spam Collection Dataset
# -------------------------------
# Make sure you have downloaded spam.csv from: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
df = pd.read_csv("spam.csv", encoding='latin-1')
df = df[['v1','v2']]  # keep only label and message
df.rename(columns={'v1':'label','v2':'message'}, inplace=True)
df['label'] = df['label'].map({'ham':0,'spam':1})

print("=" * 50)
print("SPAM CLASSIFIER - Improved Model")
print("=" * 50)
print(f"\nDataset loaded. Total messages: {len(df)}")
print(f"Spam messages: {df['label'].sum()}")
print(f"Ham messages: {len(df) - df['label'].sum()}")

# -------------------------------
# 2. Preprocess text
# -------------------------------
def preprocess(text):
    text = text.lower()                       # lowercase
    # Keep important spam indicators like $ ! 
    text = re.sub(r'http\S+|www\S+', 'httplink', text)  # replace URLs
    text = re.sub(r'\d+', 'number', text)     # replace numbers with 'number'
    text = re.sub(r'[^\w\s!$£]', '', text)    # keep ! and $ signs (spam indicators)
    text = text.strip()
    return text

df['message'] = df['message'].apply(preprocess)

# -------------------------------
# 3. TF-IDF Vectorization (Improved)
# -------------------------------
# Using bigrams (ngram_range) to catch phrases like "free winner", "call now"
# Lowered min_df to catch rare spam words
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),      # Use unigrams and bigrams
    max_features=5000,        # Limit vocabulary size
    min_df=2,                 # Minimum document frequency
    sublinear_tf=True         # Apply sublinear tf scaling
)
X = vectorizer.fit_transform(df['message'])
y = df['label']

# -------------------------------
# 4. Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# -------------------------------
# 5. Train Naive Bayes model (Better for text classification!)
# -------------------------------
model = MultinomialNB(alpha=0.1)  # alpha for smoothing
model.fit(X_train, y_train)

# -------------------------------
# 6. Test accuracy
# -------------------------------
y_pred = model.predict(X_test)
print("\n" + "=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# -------------------------------
# 7. USER INPUT
# -------------------------------
print("\n" + "=" * 50)
print("Enter messages to classify (type 'exit' to quit)")
print("=" * 50)

while True:
    user_message = input("\n📩 Your message: ")
    if user_message.lower() == "exit":
        print("Program ended. Goodbye!")
        break

    # Preprocess user input exactly like training data
    user_message_clean = preprocess(user_message)
    message_vector = vectorizer.transform([user_message_clean])
    
    # Get prediction and probability
    prediction = model.predict(message_vector)
    proba = model.predict_proba(message_vector)[0]
    
    spam_confidence = proba[1] * 100
    ham_confidence = proba[0] * 100

    print("-" * 40)
    if prediction[0] == 1:
        print(f"🔴 SPAM DETECTED! (Confidence: {spam_confidence:.1f}%)")
    else:
        print(f"🟢 Not Spam (Ham) (Confidence: {ham_confidence:.1f}%)")
    
    # Show warning for borderline cases
    if 30 < spam_confidence < 70:
        print("⚠️  Note: This message is borderline - review manually")
