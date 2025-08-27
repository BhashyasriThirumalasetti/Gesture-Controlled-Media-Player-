import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

CSV_FILE = "gestures.csv"

# Load dataset
df = pd.read_csv(CSV_FILE)

# Split into features and labels
X = df.drop("label", axis=1).values
y = df["label"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Model accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

# Save model
with open("gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("[OK] Saved model to gesture_model.pkl")
