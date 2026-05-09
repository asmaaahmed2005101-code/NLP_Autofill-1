import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv("data.csv")

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['text'])

def suggest_autofill(user_input):
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()
    return data['text'][index]

st.title("NLP Autofill System")

user_input = st.text_input("Enter your sentence:")

if user_input:
    st.write(suggest_autofill(user_input))
