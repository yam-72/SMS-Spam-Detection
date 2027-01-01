
import pandas as pd

# Step 1: Load the original dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

print("Original dataset shape:", df.shape)

# Step 2: Keep only the two useful columns
df = df[["v1", "v2"]]

# Step 3: Rename the columns
df.columns = ["label", "message"]

# Step 4: Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Step 5: Remove missing records
df = df.dropna()

# Step 6: Check duplicate records
print("\nDuplicate messages:", df.duplicated().sum())

# Step 7: Remove duplicate records
df = df.drop_duplicates()

# Step 8: Reset the row numbers
df = df.reset_index(drop=True)

# Step 9: Display the cleaned dataset
print("\nCleaned dataset shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nFirst 5 cleaned messages:")
print(df.head())

# Step 10: Save the cleaned dataset
df.to_csv("cleaned_spam.csv", index=False)

print("\nCleaned dataset saved successfully!")
