# STEP 5: Train Crop Recommendation Model

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Load dataset
data = pd.read_csv("dataset/Crop_recommendation.csv")

# 2. Split features and target
X = data.drop('label', axis=1)
y = data['label']

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# 5. Train model
model.fit(X_train, y_train)

# 6. Test model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100)

# 7. Save model
joblib.dump(model, "model/crop_model.pkl")

print("Model saved successfully")
