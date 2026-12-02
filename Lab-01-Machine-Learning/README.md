# Lab 01: Sentiment Analysis Using Traditional Machine Learning

## Laboratory Session
Lab 01 – Sentiment Analysis Using Traditional Machine Learning (Bag of Words)

## Objective
The objective of this practical was to practice basic Natural Language Processing (NLP) tasks, including text preprocessing, feature extraction (Bag of Words), and training a traditional Machine Learning model to classify the sentiment of sentences as positive or negative.

## Tasks and Implementation
The practical was completed using Python and Jupyter Notebook. The following steps were taken:

1. **Data Loading:** Downloaded the "Sentiment Labelled Sentences" dataset from the UCI Machine Learning Repository and loaded it into a Pandas DataFrame.
2. **Text Preprocessing:** 
   - Converted all text to lowercase.
   - Used Regular Expressions (Regex) to remove punctuation and unnecessary special characters.
   - Removed extra whitespace.
   - Created a new `clean_text` column containing the processed sentences.
3. **Data Exploration:** Displayed random samples of positive and negative sentences to observe vocabulary differences. Generated a frequency distribution of the most common words.
4. **Data Splitting:** Split the dataset into Training (80%) and Testing (20%) sets using `train_test_split` from Scikit-learn.
5. **Feature Extraction:** Applied `CountVectorizer` to create a Bag of Words (BOW) representation of the text.
6. **Model Training:** Trained a **Logistic Regression** classifier (max_iter=1000) on the Bag of Words features.
7. **Evaluation:** Evaluated the model using Accuracy, Precision, Recall, and F1-Score.

*Notebook file:* [Lab01_Sentiment.ipynb](notebook/Lab01_Sentiment.ipynb)

## Results and Evidence

### 1. Data Loading
![Data loaded](screenshots/01_data_loaded.png)
3000 sentences loaded – 1500 positive and 1500 negative.

### 2. Text Preprocessing
![Clean text](screenshots/02_clean_text.png)
Example: "Good case, Excellent value." → "good case excellent value"

### 3. Data Exploration
![Word charts](screenshots/03_word_charts.png)

### 4. Model Evaluation
![Classification report](screenshots/04_classification_report.png)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.83 | 0.78 | 0.80 |
| Positive | 0.79 | 0.84 | 0.82 |
| **Accuracy** | | | **0.81** |

![Confusion matrix](screenshots/05_confusion_matrix.png)
233 true negatives, 253 true positives, 67 false positives, 47 false negatives.

### 5. Testing with New Sentences
![New sentences](screenshots/06_new_sentences.png)

| Sentence | Prediction | Correct? |
|---|---|---|
| This phone is amazing, I love it | Positive | ✅ |
| Terrible service, never coming back | Negative | ✅ |
| This is not good | Negative | ✅ |
| Not bad at all | Negative | ❌ |
| Oh great, it broke again after one day | Positive | ❌ |

The model classified 3 out of 5 sentences correctly.

## Observations
- **What worked:** The text preprocessing step was crucial. Removing punctuation and lowercasing the text prevented the model from treating words like "Good" and "good" as two different features.
- **Challenges:** Building a Bag of Words (BOW) representation resulted in a very sparse matrix. This happens because most sentences only use a tiny fraction of the total vocabulary. 
- **Limitation:** Traditional ML models like SVM treat words independently. They do not understand context or sarcasm (e.g., "Oh great, another flat tire" would likely be misclassified as positive because of the word "great").

## Learning Outcomes
By completing this lab, I can:
- Perform basic text cleaning and preprocessing using Python and Regex.
- Convert raw text into numerical data using Bag of Words.
- Train and evaluate a traditional machine learning classifier.
- Understand the limitations of traditional ML when applied to natural language, which justifies the need for Deep Learning and Large Language Models (LLMs).
