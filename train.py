from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def load_data():
    data_path = Path(__file__).resolve().parent / "data" / "ai4i2020.csv"
    df = pd.read_csv(data_path)

    # Rename kolom fitur
    df = df.rename(columns={'Air temperature [K]': 'air_temp_k', 'Process temperature [K]': 'process_temp_k', 'Rotational speed [rpm]': 'rotational_speed_rpm', 'Torque [Nm]': 'torque_nm', 'Tool wear [min]': 'tool_wear_min'})

    X = df[['air_temp_k', 'process_temp_k', 'rotational_speed_rpm', 'torque_nm', 'tool_wear_min']]

    y = df["Machine failure"]

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

def train_model(X_train, y_train):
    config = {
        'n_estimators': 50,
        'max_depth': 10,
        'random_state': 42
    }

    model = RandomForestClassifier(**config)
    model.fit(X_train, y_train)

    return model

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average='binary')
    print(f"Accuracy: {accuracy}")
    print(f"F1 Score: {f1}")

    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w") as f:
        json.dump({"accuracy": round(accuracy, 4), "f1": round(f1, 4)}, f)
