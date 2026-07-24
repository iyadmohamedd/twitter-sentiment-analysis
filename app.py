import streamlit as st
import joblib

# Load the model and vectorizer once, then cache so they don't reload on every interaction
@st.cache_resource
def load_artifacts():
    model = joblib.load("sentiment_model.joblib")
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    return model, vectorizer

model, vectorizer = load_artifacts()

# Map the model's numeric labels (-1, 0, 1) to readable words + an emoji
label_map = {-1: "Negative", 0: "Neutral", 1: "Positive"}
emoji_map = {-1: "😞", 0: "😐", 1: "😊"}

st.title("Twitter Sentiment Analysis")
st.write("Type a sentence and the model predicts whether it's negative, neutral, or positive.")

user_text = st.text_area("Enter text:", height=120, placeholder="e.g. this is the best decision ever made")

if st.button("Analyze"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        # Vectorize with the SAME fitted vectorizer from training, then predict
        X = vectorizer.transform([user_text])
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]

        # Headline result
        st.subheader(f"{emoji_map[prediction]} {label_map[prediction]}")

        # Confidence for all three classes, as bars
        st.write("**Confidence:**")
        for cls, prob in zip(model.classes_, probabilities):
            st.write(f"{label_map[cls]}: {prob:.1%}")
            st.progress(float(prob))