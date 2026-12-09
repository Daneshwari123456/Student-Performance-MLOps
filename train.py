import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data = pd.read_csv(os.path.join(BASE_DIR, "student_data.csv"))

# Features and target
X = data[['studytime', 'failures', 'absences', 'G1', 'G2']]
y = data['G3']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save model
joblib.dump(model, os.path.join(BASE_DIR, "student_model.pkl"))

# MLflow tracking
mlflow.set_experiment("Student Performance Prediction")

with mlflow.start_run():

    mlflow.log_param("model", "RandomForestRegressor")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("test_size", 0.2)

    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2_Score", r2)

    mlflow.sklearn.log_model(
    model,
    name="student_g3_regressor",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

print("Training completed successfully!")
print("Model saved as student_model.pkl")
print("MLflow tracking completed!")
