import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load saved model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
cv = pickle.load(open("vectorizer.pkl", "rb"))

ps = PorterStemmer()

def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = text.split()
    text = [ps.stem(word) for word in text if word not in stopwords.words('english')]
    return ' '.join(text)

# Streamlit UI
st.title("Hotel Review Sentiment Analysis")

user_input = st.text_area("Enter your hotel review:")

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review")
    else:
        processed = preprocess(user_input)
        vector = cv.transform([processed]).toarray()
        result = model.predict(vector)

        if result[0] == 1:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")
