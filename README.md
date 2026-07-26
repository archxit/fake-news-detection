# AI-Powered Fake News Detection Using Text Classification

## Overview

This project implements an end-to-end machine learning pipeline for
classifying news articles as fake or real using Natural Language Processing
and supervised machine learning.

## Dataset

The project uses the ISOT Fake News Dataset consisting of separate
Fake.csv and True.csv files.

After duplicate removal and preprocessing, approximately 38,000 articles
were retained for experimentation.

## Pipeline

Raw News
→ Data Cleaning
→ Tokenization
→ Stopword Removal
→ Exploratory Data Analysis
→ TF-IDF Feature Extraction
→ Model Training
→ Model Evaluation
→ Fake/Real Prediction

## Models

Four classification algorithms were implemented and compared:

- K-Nearest Neighbors
- Logistic Regression
- Random Forest
- Multi-Layer Perceptron Neural Network

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| KNN | 88.65% | 86.24% | 94.36% | 90.12% |
| Logistic Regression | 98.24% | 97.61% | 99.22% | 98.41% |
| Random Forest | 98.38% | 97.70% | 99.39% | 98.54% |
| MLP Neural Network | 98.82% | 98.55% | 99.32% | 98.93% |

The MLP achieved the highest overall predictive performance, while Logistic
Regression provided strong performance with substantially lower
computational cost.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- WordCloud
- Jupyter Notebook

## Limitations

The system performs text classification rather than factual verification.
Dataset-specific source and formatting patterns may contribute to the high
test performance, so generalization to unseen news sources requires further
evaluation.

## Future Work

Future extensions include:

- cross-dataset evaluation
- improved source-artifact removal
- Word2Vec/GloVe representations
- transformer-based models
- external evidence retrieval
- factual verification

## Author

AI/ML Summer Internship Project