import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Load CSV file
df = pd.read_csv("IRIS.csv")

print("--- Dataset Sample ---")
print(df.head())

# Features
X = df[['sepal_length',
        'sepal_width',
        'petal_length',
        'petal_width']]

# Target
y = df['species']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train Decision Tree
clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X_train, y_train)

# Accuracy
train_accuracy = clf.score(X_train, y_train)
test_accuracy = clf.score(X_test, y_test)

print("\n--- Model Evaluation ---")
print(f"Training Accuracy: {train_accuracy*100:.2f}%")
print(f"Testing Accuracy: {test_accuracy*100:.2f}%")

# Predict a new sample
new_sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = clf.predict(new_sample)

print("\nPredicted Species:", prediction[0])

# Plot Tree
plt.figure(figsize=(12,8))

plot_tree(
    clf,
    feature_names=X.columns,
    class_names=clf.classes_,
    filled=True,
    rounded=True
)

plt.title("Iris Decision Tree")
plt.show()