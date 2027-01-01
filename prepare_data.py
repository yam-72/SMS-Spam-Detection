
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Step 1: Load cleaned dataset
df = pd.read_csv("cleaned_spam.csv")

# Step 2: Separate messages and labels
X = df["message"]
y = df["label"].map({"ham": 0, "spam": 1})

# Step 3: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 4: Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=2
)

# Step 5: Learn vocabulary from training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Step 6: Transform testing data
X_test_tfidf = vectorizer.transform(X_test)

# Step 7: Display results
print("\n--- DATA PREPARATION RESULTS ---")

print("Total messages:", len(df))
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))

print("\nTraining matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)

print("\nNumber of TF-IDF features:", len(vectorizer.get_feature_names_out()))

print("\nFirst 10 features:")
print(vectorizer.get_feature_names_out()[:10])

print("\nData preparation completed successfully!")
