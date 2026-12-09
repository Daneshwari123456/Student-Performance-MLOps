
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("Student_Performance_MLOps/student_data.csv")

# Select features
X = data[['studytime', 'failures', 'absences', 'G1', 'G2']]
y = data['G3']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MLflow tracking
mlflow.set_experiment("Student Performance Prediction")

with mlflow.start_run():

    model = RandomForestRegressor(random_state=42)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("MAE:", mae)
    print("R2 Score:", r2)

    # Log parameters and metrics
    mlflow.log_param("model", "RandomForestRegressor")
    mlflow.log_param("test_size", 0.2)

    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("R2_Score", r2)

    # Save model
    joblib.dump(model, "model.pkl")

    mlflow.log_artifact("model.pkl")

    print("Model trained successfully!")

