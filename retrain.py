import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

def remove_leakage(text):
    # If it's not a string, return as is
    if not isinstance(text, str):
        return str(text)
    # Search for '(Reuters) - ' within the first 100 characters, if found, remove it and everything before it.
    match = re.search(r'^.{0,100}\(Reuters\)\s*-\s*', text, flags=re.IGNORECASE)
    if match:
        text = text[match.end():]
    return text

def wordopt(text):
    if not isinstance(text, str):
        return str(text)
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

def main():
    print("Loading datasets...")
    data_Fake = pd.read_csv("Fake.csv")
    data_True = pd.read_csv("True.csv")

    data_Fake["class"] = 0
    data_True["class"] = 1

    # Remove the last 10 rows from datasets like in original notebook
    data_Fake.drop(data_Fake.tail(10).index, inplace=True)
    data_True.drop(data_True.tail(10).index, inplace=True)

    print("Removing data leakage (Reuters datelines) from True data...")
    data_True['text'] = data_True['text'].apply(remove_leakage)
    
    # Also clean fake data just in case
    data_Fake['text'] = data_Fake['text'].apply(remove_leakage)

    data_merge = pd.concat([data_Fake, data_True], axis=0)
    data = data_merge.drop(['title','subject','date'], axis=1)
    data = data.sample(frac=1).reset_index(drop=True)

    print("Applying text preprocessing (wordopt)...")
    data['text'] = data['text'].apply(wordopt)

    x = data['text']
    y = data['class']

    print("Splitting dataset into train/test...")
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)

    print("Fitting TF-IDF Vectorizer...")
    vectorization = TfidfVectorizer()
    xv_train = vectorization.fit_transform(x_train)
    xv_test = vectorization.transform(x_test)

    print("Training Logistic Regression Model...")
    LR = LogisticRegression()
    LR.fit(xv_train, y_train)

    pred_lr = LR.predict(xv_test)
    acc = accuracy_score(y_test, pred_lr)
    print(f"Model accuracy on test set: {acc:.4f}")

    print("Saving updated models locally...")
    joblib.dump(vectorization, "vectorizer.jb")
    joblib.dump(LR, "lr_model.jb")
    print("Retraining completed fully! Models 'vectorizer.jb' and 'lr_model.jb' have been updated.")

if __name__ == "__main__":
    main()
