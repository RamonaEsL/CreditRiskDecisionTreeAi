# Credit Risk Rule-Based AI

This project compares two rule-based AI algorithms
for credit risk classification.

## Algorithms

1. Rule-Based Decision Tree
2. Weighted Risk Scoring System

## Dataset

The Credit Risk Dataset was supplied with the assignment.

It contains 1120 labelled records and 280 unlabelled
records. After removing repeated labelled profiles,
813 records are used for evaluation.

Missing account values are replaced with unknown.

## Installation

```bash
pip install pandas matplotlib scikit-learn
```

## Run the Project

```bash
python main.py
```

## Results

The program creates classification reports, confusion
matrices, performance metrics and prediction files
in the results folder.

## Evaluation Metrics

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix

## Conclusion

The decision tree achieved 67.28% accuracy, while the
weighted scoring algorithm achieved 66.05% accuracy.

The decision tree also achieved a higher macro F1-score.
However, weighted scoring identified more bad-risk records.