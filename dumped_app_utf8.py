import pandas as pd
import numpy as py
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection  import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
import re
import string
data_Fake = pd.read_csv("Fake.csv")
data_True = pd.read_csv("True.csv")
data_Fake.head()
data_True.head()
data_Fake.tail()

data_Fake.tail()
data_Fake["class"] = 0
data_True["class"] = 1
data_Fake.shape, data_True.shape
data_Fake_manual_testing = data_Fake.tail(10)
for i in range(23480, 23470, -1):
    data_Fake.drop([i], axis = 0, inplace = True)

data_True_manual_testing = data_True.tail(10)
for i in range(21416, 21406, -1):
    data_True.drop([i], axis = 0, inplace = True)
data_Fake.shape, data_True.shape
data_Fake_manual_testing.loc[:, "class"] = 0
data_True_manual_testing.loc[:, "class"] = 1
data_Fake_manual_testing.head(10)
data_True_manual_testing.head(10)
data_merge = pd.concat([data_Fake, data_True], axis = 0)
data_merge.head(10)
data_merge.columns
data = data_merge.drop(['title','subject','date'], axis = 1)
data.isnull().sum()
data = data.sample(frac = 1)
data.head()
data.reset_index(inplace = True)
data.drop(['index'], axis = 1, inplace = True)
data.columns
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
data['text'] = data['text'].apply(wordopt)
x = data['text']
y = data['class']

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.25)
 
from sklearn.feature_extraction.text import TfidfVectorizer

vectorization = TfidfVectorizer()

xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)
from sklearn.linear_model import LogisticRegression
LR = LogisticRegression()
LR.fit(xv_train, y_train)
pred_lr = LR.predict(xv_test)
LR.score(xv_test, y_test)
print(classification_report(y_test, pred_lr))
import joblib

joblib.dump(vectorization,"vectorizer.jb")
joblib.dump(LR,"lr_model.jb")
import os
os.listdir()