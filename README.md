# Spam Email Classifier

A machine learning-based spam filter built using TF-IDF vectorization and multiple classifiers (Logistic Regression, SVM, and Naive Bayes). This project uses the Spam Ham Dataset from Kaggle to detect spam emails with high accuracy, focusing on practical ML workflows like preprocessing, cross-validation, and model comparison. It was created as part of my ML learning journey to practice text classification and evaluation metrics.

## Key Features
- **Data Preprocessing**: Lowercasing, punctuation removal, stop-word filtering, and Porter stemming.
- **Vectorization**: TF-IDF with 5000 max features and bigrams (1-2 n-grams).
- **Models**: 
  - Logistic Regression (with balanced class weights)
  - Linear SVM
  - Multinomial Naive Bayes
- **Evaluation**: 5-fold stratified cross-validation with metrics (accuracy, precision, recall, F1-score).
- **Analysis**: Confusion matrices, top feature words (spam/ham), and custom prediction function for new emails.
- **Results**: Achieved ~96-98% accuracy across models, with LogReg excelling in precision and Naive Bayes in recall.

## Results Summary

### Model Comparison (Cross-Validation Averages)
| Model          | Accuracy | Precision | Recall | F1-Score |
|----------------|----------|-----------|--------|----------|
| LogReg         | 0.9702   | 0.9122    | 0.9933 | 0.9509   |
| SVM            | 0.9836   | 0.9695    | 0.9740 | 0.9717   |
| Naive Bayes    | 0.9489   | 0.8742    | 0.9633 | 0.9164   |

LogReg provides the best balance for spam filtering (high precision to avoid false positives), while Naive Bayes is faster and has higher recall.

### Confusion Matrix Examples
![LogReg Confusion Matrix](figures/LogReg_confusion_matrix.png)
*LogReg: Low false negatives, excellent precision.*

![MNB Confusion Matrix](figures/MultinomialNB_confusion_matrix.png)
*MNB: Higher recall but more false positives.*

### Top Spam/Ham Words (from LogReg Coefficients)
**Top 20 Spam Words** (positive coefficients): subject (3.2585), http (3.1429), remov (2.6464), ...  
**Top 20 Ham Words** (negative coefficients): enron (-5.0554), deal (-3.6834), meter (-3.5179), ...  

## Usage
Run the main script: `python spam_classifier.py`

- **Train and Evaluate**: The script trains models, performs CV, and generates reports/matrices.
- **Predict New Email**: Use the `predict_email(text, model)` function. Example:
  ```python
  text = "Congratulations! You've won $1,000,000! Click here to claim."
  label, confidence, probs = predict_email(text, logreg)
  print(f"Prediction: {label} ({confidence:.2%} confidence)")
