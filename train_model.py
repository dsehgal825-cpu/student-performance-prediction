
import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

os.makedirs(MODEL_DIR, exist_ok=True)

# Demonstration dataset
# Study Hours, Attendance, Previous Marks

X = np.array([
    [1, 40, 30],
    [2, 50, 40],
    [3, 60, 45],
    [4, 65, 50],
    [5, 70, 60],
    [6, 75, 65],
    [7, 80, 70],
    [8, 85, 75],
    [9, 90, 80],
    [10, 95, 90],
    [2, 60, 35],
    [4, 70, 55],
    [6, 80, 60],
    [8, 90, 85],
    [3, 75, 65],
    [5, 85, 70],
    [7, 90, 80],
    [9, 95, 90],
    [1, 45, 35],
    [10, 98, 95]
])

y = np.array([
    30, 38, 45, 50, 60,
    65, 72, 78, 85, 94,
    40, 55, 65, 88, 62,
    72, 82, 92, 32, 97
])

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

model_path = os.path.join(
    MODEL_DIR,
    "student_model.pkl"
)

joblib.dump(model, model_path)

print("Model training completed!")
print("Model saved successfully:", model_path)
