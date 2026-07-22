


import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

with open("models/accuracy.txt", "r") as f:
    accuracy = f.read()

st.sidebar.success(f"Model Accuracy: {accuracy}%")

st.sidebar.title("Project Details")

st.sidebar.write("**Project:** Social Media Negative Content Detection")
st.sidebar.write("**Algorithm:**  Mutlinomial Naive Bayes") 
st.sidebar.write("**Feature Extraction:** TF-IDF")
st.sidebar.write("**Language:** Python")

st.sidebar.header("Sample Inputs")

st.sidebar.write("""
• I hate you

• Have a nice day

• You are stupid

• You are amazing

• Congratulations!
""")



# Download stopwords
nltk.download('stopwords')

# Load model and vectorizer
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]

    return " ".join(words)

# Streamlit UI
st.title("📱 Social Media Negative Content Detection")
st.markdown("### Machine Learning Based Hate Speech Detection System")
st.write("Enter a social media comment below.")

user_input = st.text_area("Enter Text")

if st.button("Predict"):

    cleaned = clean_text(user_input)
    st.subheader("Cleaned Text")
    st.write(cleaned)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)

    probability = model.predict_proba(vector)
    confidence = max(probability[0]) * 100
    st.subheader("Confidence")
    st.write(f"{confidence:.2f}%")

    # Change these labels if your dataset uses different values
    if prediction[0] == 0:
       st.error("🚫 Hate Speech")

    elif prediction[0] == 1:
       st.warning("⚠ Offensive Language")

    else:
       st.success("😊 Normal Content")

    st.write(f"### Confidence: {confidence:.2f}%")


    st.markdown("---")
    st.write("Developed using Python, Streamlit, Scikit-learn, and NLTK")