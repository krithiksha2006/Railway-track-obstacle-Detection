import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Labeled data load pண்ணுங்க
df = pd.read_csv("outputs/features_labeled.csv")

# object_class (text) -a number ah convert pண்ணுங்க
df['object_class_encoded'] = df['object_class'].astype('category').cat.codes

# Features (input) and target (output) decide pண்ணுங்க
X = df[['confidence', 'bbox_area', 'num_objects', 'object_class_encoded']]
y = df['severity']

# Train and test data split pண்ணுங்க (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Random Forest model create pண்ணி train pண்ணுங்க
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test data-la evlo accurate ah predict pண்ணுதுனு check pண்ணுங்க
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\n✅ Model trained successfully!")
print(f"Accuracy: {accuracy * 100:.2f}%\n")
print("Detailed Report:")
print(classification_report(y_test, predictions))

# Model-ஐ file ah save pண்ணுங்க (later use pண்ண)
os.makedirs("models", exist_ok=True)
with open("models/severity_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model saved to models/severity_model.pkl")