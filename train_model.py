
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# STEP 1: LOAD CLEANED DATASET
# ==========================================

df = pd.read_csv("cleaned_spam.csv")

# ==========================================
# STEP 2: SEPARATE INPUT AND OUTPUT
# ==========================================

X = df["message"]
y = df["label"].map({"ham": 0, "spam": 1})

# ==========================================
# STEP 3: SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# STEP 4: CONVERT TEXT INTO NUMBERS
# ==========================================

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=2
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ==========================================
# STEP 5: CREATE MODEL
# ==========================================

model = ComplementNB()

# ==========================================
# STEP 6: TRAIN MODEL
# ==========================================

model.fit(X_train_tfidf, y_train)

print("\nModel training completed successfully!")

# ==========================================
# STEP 7: MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test_tfidf)

# ==========================================
# STEP 8: EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n--- MODEL EVALUATION ---")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n--- CLASSIFICATION REPORT ---")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"],
        zero_division=0
    )
)

print("\n--- CONFUSION MATRIX ---")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# STEP 9: SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    {
        "model": model,
        "vectorizer": vectorizer
    },
    "complement_spam_detector.pkl"
)

print("\nModel saved successfully as complement_spam_detector.pkl")

print("\nAI model trained, evaluated and saved successfully!")
