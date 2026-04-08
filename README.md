# 🐦 Twitter Sentiment Analysis
### NLP-powered tweet classifier with real-time prediction and batch processing

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.7+-154F5B?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## 📌 Overview

A full end-to-end Natural Language Processing pipeline that classifies tweets as **Positive**, **Negative**, or **Neutral**. Built with a LinearSVC model trained on TF-IDF features, deployed as an interactive Streamlit web application supporting both real-time prediction and large-scale CSV batch processing.

> 🎯 **78% classification accuracy** across 3 sentiment classes on labeled tweet datasets.

---

## 🚀 Live Demo

> *(Add your Streamlit Cloud / Hugging Face Spaces link here)*

---

## 📸 Screenshots

> *(Add screenshots of your Streamlit app here)*

---

## ✨ Features

- ✅ **Real-time sentiment prediction** — paste any tweet and get instant results
- ✅ **Confidence scores** — see how confident the model is for each prediction
- ✅ **CSV batch processing** — upload thousands of tweets and classify them all at once
- ✅ **Visual analytics dashboard** — interactive Plotly charts showing sentiment distribution
- ✅ **Robust text preprocessing** — handles noise, slang, URLs, and special characters
- ✅ **Clean, interactive UI** — built with Streamlit for a smooth user experience

---

## 🧠 Model & Approach

### Pipeline Overview

```
Raw Tweet
    │
    ▼
┌─────────────────────────┐
│   Text Preprocessing     │
│  • Regex cleaning        │
│  • Lowercasing           │
│  • Tokenization          │
│  • Stopword removal      │
│  • Lemmatization         │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│   Feature Engineering    │
│  • TF-IDF Vectorization  │
│  • N-gram extraction     │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│   LinearSVC Classifier   │
│  • 78% accuracy          │
│  • 3-class prediction    │
└─────────────────────────┘
    │
    ▼
Sentiment: Positive / Negative / Neutral
```

### Why LinearSVC?
LinearSVC consistently outperforms more complex models (Naive Bayes, Logistic Regression) on high-dimensional TF-IDF sparse matrices while training significantly faster — making it ideal for text classification tasks.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.8+ |
| ML / NLP | Scikit-learn, NLTK, LinearSVC, TF-IDF |
| Data | Pandas, NumPy |
| Visualization | Plotly |
| Deployment | Streamlit |
| Text Cleaning | Regex, NLTK Stopwords, WordNetLemmatizer |

---

## 📁 Project Structure

```
twitter-sentiment-analysis/
│
├── app.py                  # Streamlit web application
├── model/
│   ├── train.py            # Model training script
│   ├── predict.py          # Prediction functions
│   └── sentiment_model.pkl # Saved trained model
│
├── preprocessing/
│   └── text_cleaner.py     # Text preprocessing pipeline
│
├── data/
│   └── tweets.csv          # Labeled training dataset
│
├── notebooks/
│   └── EDA.ipynb           # Exploratory data analysis
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK data
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

### 5. Run the app
```bash
streamlit run app.py
```

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | 78% |
| Classes | Positive, Negative, Neutral |
| Vectorizer | TF-IDF |
| Classifier | LinearSVC |
| Training Data | Labeled tweet dataset |

---

## 🔍 How It Works

1. **Input** — User enters a tweet or uploads a CSV file
2. **Preprocessing** — Text is cleaned using regex, tokenized, stopwords removed, and lemmatized
3. **Vectorization** — Cleaned text is converted to TF-IDF feature vectors
4. **Prediction** — LinearSVC model predicts sentiment class + confidence score
5. **Output** — Result displayed with visual analytics

---

## 📦 Requirements

```txt
streamlit
scikit-learn
nltk
pandas
numpy
plotly
```

---

## 🙋‍♂️ Author

**Muhammad Usman Ali**
- 📧 muhammadusmanalyy@gmail.com
- 💼 [LinkedIn](https://linkedin.com/in/your-profile)
- 🐙 [GitHub](https://github.com/your-username)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## ⭐ Show your support

If you found this project useful, please consider giving it a **star** ⭐ — it helps others discover it!

---

*Built with ❤️ by Muhammad Usman Ali*
