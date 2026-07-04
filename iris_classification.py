# Import required libraries

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

# Load dataset
iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add species names
df["species"] = iris.target
df["species"] = df["species"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})

# Display first five rows
print(df.head())

# Dataset information
print("\nShape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nSpecies Count:")
print(df["species"].value_counts())

# -------------------------------
# Step 4: Data Visualization
# -------------------------------

sns.pairplot(df, hue="species")

plt.savefig("pairplot.png")   # Saves the image in your project folder

plt.show()
# -------------------------------
# Step 5: Split Dataset
# -------------------------------

from sklearn.model_selection import train_test_split

# Features (X) and Target (y)
X = iris.data
y = iris.target

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
# -------------------------------
# Step 6: Train Random Forest Model
# -------------------------------

from sklearn.ensemble import RandomForestClassifier

# Create the model
model = RandomForestClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

print("✅ Model trained successfully!")
# -------------------------------
# Step 7: Make Predictions
# -------------------------------

y_pred = model.predict(X_test)

print("Predicted Values:")
print(y_pred)
# -------------------------------
# Step 8: Evaluate the Model
# -------------------------------

from sklearn.metrics import accuracy_score, classification_report

accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
# -------------------------------
# Step 9: Confusion Matrix
# -------------------------------

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")

plt.show()
# -------------------------------
# Step 10: Predict a New Flower
# -------------------------------

sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("\nPredicted Species:")
print(iris.target_names[prediction][0])
# -------------------------------
# Step 11: Feature Importance
# -------------------------------

importance = model.feature_importances_

features = iris.feature_names

plt.figure(figsize=(8,5))

plt.bar(features, importance)

plt.title("Feature Importance")
plt.xticks(rotation=15)

plt.savefig("feature_importance.png")

plt.show()