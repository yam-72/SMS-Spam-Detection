
import pandas as pd

# Step 1: Load the Kaggle dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Step 2: Display dataset information
print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- FIRST 5 MESSAGES ---")
print(df.head())

print("\n--- DATASET INFORMATION ---")
df.info()

print("\n--- SPAM AND HAM COUNTS ---")
print(df.iloc[:, 0].value_counts())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())
