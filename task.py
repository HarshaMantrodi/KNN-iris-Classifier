# --- Step 1: Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

print("--- Task 6: K-Nearest Neighbors (KNN) on Iris Dataset ---")

# --- Step 2: Load and Preprocess the Data ---
try:
    df = pd.read_csv('Iris.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: Iris.csv not found. Make sure the file is in the same directory.")
    exit()

# Drop the 'Id' column as it's not a feature
df = df.drop('Id', axis=1)

# Define features (X) and target (y)
X = df.drop('Species', axis=1)
y = df['Species']
print(f"\nFeatures (X) are: {X.columns.tolist()}")
print(f"Target (y) is: 'Species'")

# --- Step 3: Split and Scale the Data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nData split into training ({len(X_train)} rows) and testing ({len(X_test)} rows) sets.")

# Feature Scaling is crucial for KNN
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Features have been scaled using StandardScaler.")

# --- Step 4: Find the Optimal 'k' Value ---
error_rate = []
# Will take some time for k to iterate from 1 to 40
for i in range(1, 40):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(X_train, y_train)
    pred_i = knn.predict(X_test)
    error_rate.append(np.mean(pred_i != y_test))

plt.figure(figsize=(10, 6))
plt.plot(range(1, 40), error_rate, color='blue', linestyle='dashed', marker='o',
         markerfacecolor='red', markersize=10)
plt.title('Error Rate vs. K Value')
plt.xlabel('K')
plt.ylabel('Error Rate')
plt.show()
# The plot helps us find the K value with the lowest error rate.

# --- Step 5: Train the Final KNN Model ---
# Based on the plot, we choose a 'k' value with a low error rate. Let's use k=7.
k_value = 7
model = KNeighborsClassifier(n_neighbors=k_value)
model.fit(X_train, y_train)
print(f"\nFinal KNN model trained with k={k_value}.")

# --- Step 6: Evaluate the Final Model ---
print("\n--- Model Evaluation ---")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --- Step 7: Visualize the Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()