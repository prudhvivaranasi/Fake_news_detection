# 📰 Fake News Detection System

## 📌 Overview

The **Fake News Detection System** is a machine learning-based project that classifies news articles as **Real** or **Fake**. With the rapid growth of online media, misinformation has become a serious issue. This project uses **Natural Language Processing (NLP)** and **Machine Learning algorithms** to automatically detect fake news based on textual content.

---

## 🎯 Objectives

* Detect whether a news article is fake or real
* Reduce the spread of misinformation
* Apply NLP techniques for text processing
* Compare performance of multiple machine learning models

---

## ⚙️ Technologies Used

* **Programming Language:** Python
* **Libraries:**

  * Pandas
  * NumPy
  * Scikit-learn
  * NLTK
  * TensorFlow / Keras (for LSTM)
* **Tools:** Jupyter Notebook / VS Code
* **Frontend (optional):** Streamlit

---

## 📂 Dataset

* Dataset used: Fake and Real News Dataset
* Contains:

  * Title
  * Text
  * Label (Fake = 0, Real = 1)
* Source: Kaggle

---

## 🏗️ System Architecture

1. Data Collection
2. Data Preprocessing
3. Feature Extraction (TF-IDF)
4. Model Training
5. Model Evaluation
6. Prediction Interface

---

## 🔄 Methodology

* Data cleaning (removing noise, stopwords, punctuation)
* Text vectorization using **TF-IDF**
* Splitting dataset into training and testing sets
* Training models:

  * Logistic Regression
  * Naïve Bayes
  * LSTM
* Evaluating using accuracy, precision, recall, F1-score

---

## 📊 Results

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | ~98%     |
| Naïve Bayes         | ~95%     |
| LSTM                | ~99%     |

👉 LSTM performed best due to its ability to understand context.

---

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Model

```bash
python main.py
```

### 4. (Optional) Run Web App

```bash
streamlit run app.py
```

---

## 🧪 Example

**Input:**

> "Breaking news! Scientists discovered a miracle cure overnight!"

**Output:**

> ⚠️ Fake News

---

## 📈 Features

* Real-time prediction
* High accuracy models
* Easy-to-use interface
* Scalable for large datasets

---

## 🔮 Future Enhancements

* Use advanced models like BERT
* Integrate real-time news APIs
* Add multilingual support
* Improve UI/UX

---

## 📚 References

* Kaggle Dataset
* Research papers on Fake News Detection
* Scikit-learn & TensorFlow documentation

---

## 👨‍💻 Author

**Prudhvi Narayana Varanasi**

* GitHub: [https://github.com/your-username](https://github.com/your-username)
* add **screenshots**
* or create a **requirements.txt file** for you 🚀
