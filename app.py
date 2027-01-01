
import streamlit as st
import joblib

# =====================================
# STEP 1: LOAD TRAINED MODEL
# =====================================

saved_data = joblib.load("complement_spam_detector.pkl")

model = saved_data["model"]
vectorizer = saved_data["vectorizer"]

# =====================================
# STEP 2: PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="SMS Spam Detection AI",
    page_icon="📩",
    layout="centered"
)

# =====================================
# STEP 3: APPLICATION TITLE
# =====================================

st.title("📩 SMS Spam Detection AI")

st.write(
    "Enter an SMS message below to check whether "
    "it is spam or a normal message."
)

st.divider()

# =====================================
# STEP 4: USER INPUT
# =====================================

message = st.text_area(
    "Enter your SMS message:",
    placeholder="Example: Congratulations! You have won a prize...",
    height=150
)

# =====================================
# STEP 5: CLASSIFICATION
# =====================================

if st.button("Check Message", type="primary"):

    if not message.strip():

        st.warning("Please enter an SMS message.")

    else:

        message_tfidf = vectorizer.transform([message])

        prediction = model.predict(message_tfidf)[0]

        probabilities = model.predict_proba(message_tfidf)[0]

        spam_probability = probabilities[1] * 100
        ham_probability = probabilities[0] * 100

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error("🚨 SPAM MESSAGE")

        else:

            st.success("✅ HAM — NORMAL MESSAGE")

        st.write("Spam probability:")
        st.progress(float(probabilities[1]))
        st.write(f"{spam_probability:.2f}%")

        st.write("Ham probability:")
        st.progress(float(probabilities[0]))
        st.write(f"{ham_probability:.2f}%")
