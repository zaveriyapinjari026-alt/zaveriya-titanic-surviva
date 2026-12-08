# zaveriya-titanic-surviva
Titanic Survival Prediction using Machine Learning

# Titanic Survival Prediction: Logistic Regression vs Random Forest

## Project Overview

This project focuses on predicting whether a Titanic passenger survived or not using Machine Learning classification algorithms.

The main objective is to train two baseline classification models, compare their performance on unseen test data, and identify the better-performing model.

## Dataset

The project uses the Titanic dataset from the Seaborn library.

```python
sns.load_dataset('titanic')
```

- Total records: 891
- Total original columns: 15
- Target variable: `survived`
- 0 = Not Survived
- 1 = Survived

## Features Selected

The following six features were used for prediction:

| Feature | Description |
|---|---|
| pclass | Passenger ticket class |
| sex | Passenger gender |
| age | Passenger age |
| sibsp | Siblings or spouse aboard |
| parch | Parents or children aboard |
| fare | Passenger ticket fare |

## Data Preprocessing

The following preprocessing techniques were applied:

- Missing numerical values were handled using median imputation.
- Missing categorical values were handled using most frequent value imputation.
- The sex column was converted into numerical values using Ordinal Encoding.
- Unknown categories were handled using `unknown_value=-1`.
- Preprocessing was performed inside a Pipeline and fitted on training data only.

## Train-Test Split

The dataset was divided using a stratified 80:20 split.

- Training records: 712
- Testing records: 179
- Random state: 42

## Machine Learning Models

Two classification algorithms were implemented:

**1. Logistic Regression**

A supervised classification algorithm used to predict the probability of passenger survival.

**2. Random Forest Classifier**

An ensemble learning algorithm that combines multiple decision trees to make predictions.

Model parameters:
- Logistic Regression: `max_iter=1000`
- Random Forest: `n_estimators=100`, `random_state=42`

## Model Evaluation

Both models were evaluated using Accuracy, Precision, Recall and F1-score.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8045 | 0.7656 | 0.7101 | 0.7368 |
| Random Forest | 0.8268 | 0.7879 | 0.7536 | 0.7704 |

## Confusion Matrix

The Random Forest model achieved the higher F1-score.

Its confusion matrix was:

```text
[[96 14]
 [17 52]]
```

The matrix contains 179 test predictions.

## Results and Conclusion

Random Forest performed better than Logistic Regression on this test split.

It achieved:
- Accuracy: 0.8268
- Precision: 0.7879
- Recall: 0.7536
- F1-score: 0.7704

Therefore, Random Forest was selected as the better-performing model based on its F1-score.

## Dependencies

The project uses:

- Python
- Pandas
- NumPy
- Seaborn
- Matplotlib
- Scikit-learn

## How to Run

1. Clone or download this GitHub repository.
2. Open the notebook `Zaveriya_Titanic_Prediction.ipynb` in Google Colab or Jupyter Notebook.
3. Install the required libraries if they are not already installed.
4. Run all notebook cells in order.
5. Review the model comparison table and confusion matrix.

## Limitations

- The project uses only six passenger features.
- Model evaluation is based on one train-test split.
- Performance may vary with different data splits.

## Project Verification

The notebook includes verification checks to confirm:

- Selected features and dataset split.
- Model training completion.
- Evaluation metrics are between 0 and 1.
- Confusion matrix counts match the test dataset size.

All verification checks passed.
