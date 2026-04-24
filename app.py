import streamlit as st
import joblib


vectorization = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")


st.title("Fake News Detector")

st.write("Enter a News Article below to check whether it is Fake or Real.")


news_input = st.text_area("News Article", "")

import re
import string

def wordopt(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text


if st.button("Check News"):
    
    if news_input.strip():
        
        
        processed_input = wordopt(news_input)
        
        
        transform_input = vectorization.transform([processed_input])
        
        
        prediction = model.predict(transform_input)
        
        if prediction[0] == 1:
            st.success("The News is Real!")
        else:
            st.error("The News is Fake!")
    
    else:
        st.warning("Please enter some text to analyze.")