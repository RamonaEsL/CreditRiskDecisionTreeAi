from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from algorithms import decision_tree_rules, weighted_rules

# Set file and folder locations.
base = Path(__file__).resolve().parent
results = base / "results"
results.mkdir(exist_ok=True)

# Load both datasets.
data = pd.read_csv(base / "data" / "training_data.csv")
test = pd.read_csv(base / "data" / "test_data.csv")

labels = ["good", "bad"]

features = [
    "Saving accounts",
    "Checking account",
    "Credit amount",
    "Duration"
]

# Examine the original dataset.
print("DATASET INFORMATION")
print("Labelled records:", len(data))
print("Unlabelled records:", len(test))

print("Missing values:")
print(data.isna().sum())

print("Original class distribution:")
print(data["Risk"].value_counts().reindex(labels))

# Replace missing account information.
for column in ["Saving accounts", "Checking account"]:
    data[column] = data[column].fillna("unknown")
    test[column] = test[column].fillna("unknown")

# Remove repeated labelled profiles, ignoring ID.
profile_columns = [column for column in data.columns if column != "ID"]

print("Repeated labelled profiles:",data.duplicated(subset=profile_columns).sum())

data = data.drop_duplicates(subset=profile_columns).copy()

print("Records used for evaluation:", len(data))

print("Class distribution after preparation:")
print(data["Risk"].value_counts().reindex(labels))

# Separate input features and actual risk.
X = data[features]
y = data["Risk"]

# Apply Algorithm 1.
data["DECISION_TREE"] = X.apply(decision_tree_rules, axis=1)

# Apply Algorithm 2.
data["WEIGHTED"] = X.apply(weighted_rules, axis=1)

# Create the class distribution chart.
counts = y.value_counts().reindex(labels)
ax = counts.plot(kind="bar", color="steelblue", rot=0)
ax.set(title="Class Distribution", xlabel="Risk", ylabel="Number of records")
plt.tight_layout()
plt.savefig(results / "class_distribution.png", dpi=200)
plt.close()

# Evaluate both algorithms.
summary = []

for name in ["DECISION_TREE", "WEIGHTED"]:
    prediction = data[name]

    summary.append({
        "Algorithm": name,
        "Accuracy": accuracy_score(y, prediction),
        "Macro Precision": precision_score(y, prediction, labels=labels, average="macro", zero_division=0),
        "Macro Recall": recall_score(y, prediction, labels=labels, average="macro", zero_division=0),
        "Macro F1": f1_score(y, prediction, labels=labels, average="macro", zero_division=0)
    })

    print("\n", name)

    report = classification_report(y, prediction, labels=labels, zero_division=0)

    print(report)

    # Save the classification report.
    (results / (name + "_report.txt")).write_text(report, encoding="utf-8")

    # Create a confusion matrix.
    ConfusionMatrixDisplay.from_predictions(y, prediction, labels=labels, cmap="Blues", colorbar=False)

    plt.title(name + " Confusion Matrix")
    plt.tight_layout()
    plt.savefig(results / (name + "_matrix.png"), dpi=200)
    plt.close()

# Display the performance comparison.
summary = pd.DataFrame(summary)

print("\nPERFORMANCE COMPARISON")
print(summary.to_string(index=False))

print("\nMajority class baseline accuracy:", y.value_counts(normalize=True).max())

# Save predictions and metrics.
data.to_csv(results / "predictions.csv", index=False)
summary.to_csv(results / "metrics.csv", index=False)

# Create a performance comparison chart.
ax = summary.set_index("Algorithm").plot(kind="bar", ylim=(0, 1), rot=0)

ax.set(title="Algorithm Performance Comparison", ylabel="Score")

plt.tight_layout()
plt.savefig(results / "performance_comparison.png", dpi=200)
plt.close()

# Predict the unlabelled test records.
test["DECISION_TREE"] = test[features].apply(decision_tree_rules, axis=1)
test["WEIGHTED"] = test[features].apply(weighted_rules, axis=1)
test.to_csv(results / "test_predictions.csv", index=False)

print("\nUnlabelled test predictions:", len(test))
print("Results saved in the results folder.")
