
import joblib

# Step 1: Load the saved model
saved_data = joblib.load("complement_spam_detector.pkl")

model = saved_data["model"]
vectorizer = saved_data["vectorizer"]

print("=" * 45)
print("       SMS SPAM DETECTION AI")
print("=" * 45)

# Step 2: Get a message from the user
while True:

    message = input("\nEnter an SMS message (or type 'exit' to quit): ")

    if message.lower() == "exit":
        print("Thank you for using SMS Spam Detection AI!")
        break

    if not message.strip():
        print("Please enter a valid message.")
        continue

    # Step 3: Convert the message into TF-IDF features
    message_tfidf = vectorizer.transform([message])

    # Step 4: Predict the message
    prediction = model.predict(message_tfidf)[0]

    # Step 5: Get prediction probabilities
    probabilities = model.predict_proba(message_tfidf)[0]

    spam_probability = probabilities[1] * 100
    ham_probability = probabilities[0] * 100

    # Step 6: Display results
    print("\n--- PREDICTION RESULT ---")

    if prediction == 1:
        print("Classification: SPAM")
    else:
        print("Classification: HAM (NORMAL MESSAGE)")

    print(f"Spam probability: {spam_probability:.2f}%")
    print(f"Ham probability: {ham_probability:.2f}%")

    print("-" * 45)
