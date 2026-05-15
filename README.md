# Fake News Detector

An interactive Machine Learning web application built to classify news headlines and articles as either REAL or FAKE based on linguistic patterns. 

Built as part of the Elevate Labs Data Science Internship.

## Features
* Analyzes text using Natural Language Processing (TF-IDF).
* Predicts authenticity using a trained Logistic Regression model (91.40% Accuracy).
* Interactive Web UI built with Streamlit for real-time fact-checking.
* Displays a probability-based confidence score for every prediction.

## Tech Stack
* Language: Python 3
* Libraries: scikit-learn, pandas, streamlit
* Techniques: TF-IDF Vectorization, Logistic Regression

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/innocentshri/fake-news-detector.git](https://github.com/innocentshri/fake-news-detector.git)
   cd fake-news-detector
   ```

2. Install dependencies:
   ```bash
   pip install scikit-learn pandas streamlit
   ```

3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Documentation
For a detailed breakdown of the methodology, dataset, and results, please view the included Project_Report.pdf.
