
# ReviewWise – AI-Powered Vendor Improvement Dashboard

## Overview

**ReviewWise** is a **Streamlit-based web application** designed to help vendors analyze customer reviews efficiently. The application performs **sentiment analysis** on reviews, generates a **word cloud**, and provides visual summaries. It enables product owners to quickly understand customer feedback, identify key issues, and make data-driven improvements.

---

## Features

* **CSV Upload:** Upload product review CSV files for analysis.
* **Sentiment Analysis:** Classifies reviews as Positive, Negative, or Neutral using TextBlob.
* **Interactive Charts:** Displays sentiment summaries using bar charts.
* **Review Table:** Shows individual reviews along with predicted sentiment.
* **Word Cloud:** Highlights frequently used words in reviews.

---

## Project Structure

```
reviewwise-final/
│
├─ app.py                      # Main Streamlit application
├─ CLEANING.PY                  # Data cleaning and preprocessing
├─ create_db.py                 # Script to create database for reviews
├─ amazon_reviews.csv           # Sample input dataset
├─ amazon_reviews_cleaned_full_final.csv  # Cleaned dataset
├─ requirements.txt             # Python dependencies
└─ README.md                    # Project documentation
```
AI/NLP Models Used

1. TextBlob Sentiment Analysis

Purpose: Determines the sentiment polarity of each review.

Approach:

TextBlob calculates a polarity score in the range [-1, 1]

Polarity > 0 → Positive

Polarity = 0 → Neutral

Polarity < 0 → Negative

Usage: Lightweight and effective for English-language reviews.

2. (Optional/Advanced) Transformer-based Models

Models such as Flan-T5 or GPT-based pipelines can be integrated for:

Contextual sentiment detection

Generating improvement suggestions automatically

Usage: Can be added in future versions to provide more accurate, nuanced sentiment analysis.
---

## Prerequisites

* Python 3.7+
* Required Python packages (install via `requirements.txt`):

```bash
pip install -r requirements.txt
```

Manual installation:

```bash
pip install streamlit pandas matplotlib wordcloud textblob
```

---

## Running the Application

1. Clone the repository:

```bash
git clone https://github.com/rithikka135/reviewwise-final.git
cd reviewwise-final
```

2. Run the Streamlit dashboard:

```bash
streamlit run app.py
```

3. Open your browser and go to:

```
http://localhost:8501
```

---

## Usage Instructions

1. **Upload Dataset:** Click the upload button to upload a CSV file with product reviews.
2. **View Sentiments:** Sentiment analysis will automatically classify reviews as Positive, Negative, or Neutral.
3. **Analyze Reviews:** Browse through the table to view reviews with sentiment labels.
4. **Word Cloud:** Generate a word cloud to visualize frequently occurring words.

---

## Key Scripts

* **`app.py`** – Main Streamlit application for UI and visualizations.
* **`CLEANING.PY`** – Data cleaning and preprocessing.
* **`create_db.py`** – Optional script to create a MySQL database to store reviews.
* **`requirements.txt`** – Python dependencies.

---

## Sample Data

* `amazon_reviews.csv` – Raw product review dataset.
* `amazon_reviews_cleaned_full_final.csv` – Cleaned dataset ready for analysis.

---

## Future Enhancements

* Integrate advanced NLP models (BERT, LSTM) for better sentiment classification.
* Real-time review analysis via APIs.
* Generate automated suggestions for vendors based on negative feedback.
* Multi-platform dashboards with historical trends and actionable insights.
