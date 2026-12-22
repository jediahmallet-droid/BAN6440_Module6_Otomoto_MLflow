"""
BAN6440 Module 6 - Otomoto Marketing Segmentation: ANN Optimization with MLflow.
Optimizes a 3-class marketing-segmentation ANN across multiple optimizers,
tracks every configuration as a named MLflow run, registers the best model,
and evaluates it on a held-out test set. Author: Mallet Jediah Edem | IDE: PyCharm.
"""
import os
import random
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import mlflow.tensorflow
from mlflow.models import infer_signature

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam, RMSprop, SGD

# ============================================================
# 1. PROJECT AND MLflow CONFIGURATION
# ============================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
os.chdir(PROJECT_DIR)  # anchor relative MLflow paths to the project folder

DATA_FILES = list(DATA_DIR.glob("*.csv"))
if len(DATA_FILES) != 1:
    raise FileNotFoundError("Place exactly one CSV dataset in the data folder.")
DATA_PATH = DATA_FILES[0]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
EXPERIMENT_NAME = "otomoto-segmentation"
REGISTERED_MODEL_NAME = "otomoto-ann-best"
mlflow.set_experiment(EXPERIMENT_NAME)

RANDOM_STATE = 42
MAX_EPOCHS = 100
BATCH_SIZE = 32
random.seed(RANDOM_STATE); np.random.seed(RANDOM_STATE)
tf.keras.utils.set_random_seed(RANDOM_STATE)

print("=" * 65); print("OTOMOTO ANN MODEL OPTIMIZATION"); print("=" * 65)
print("Dataset:", DATA_PATH.name, "| Tracking URI:", mlflow.get_tracking_uri())

# ============================================================
# 2. LOAD AND VALIDATE THE DATASET
# ============================================================
df = pd.read_csv(DATA_PATH)
required_columns = {"customer_id", "region", "segment"}
if not required_columns.issubset(df.columns):
    raise ValueError(f"Missing required columns: {required_columns - set(df.columns)}")
if df["segment"].isnull().any():
    raise ValueError("Target column contains missing values.")
if df["segment"].nunique() != 3:
    raise ValueError("Expected three segments: 0, 1, and 2.")
df = df.drop_duplicates().reset_index(drop=True)

# customer_id is an identifier, not a marketing signal -> excluded from features.
X = df.drop(columns=["customer_id", "segment"])
y = df["segment"].astype(int)
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
numeric_features = X.select_dtypes(include=np.number).columns.tolist()
print("Numerical:", numeric_features, "| Categorical:", categorical_features)
print("Target distribution:\n", y.value_counts().sort_index())

# ============================================================
# 3. SPLIT 70 / 15 / 15 (train / validation / test)
# ============================================================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)
print(f"Split sizes -> train:{len(X_train)} val:{len(X_val)} test:{len(X_test)}")

# ============================================================
# 4. PREPROCESS (fit on TRAIN ONLY to prevent leakage)
# ============================================================
transformers = []
if numeric_features:
    transformers.append(("numeric", StandardScaler(), numeric_features))
if categorical_features:
    transformers.append(("categorical",
                         OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                         categorical_features))
preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

X_train_p = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
X_val_p = np.asarray(preprocessor.transform(X_val), dtype=np.float32)
X_test_p = np.asarray(preprocessor.transform(X_test), dtype=np.float32)
y_train_np, y_val_np, y_test_np = (y_train.to_numpy(np.int32),
                                   y_val.to_numpy(np.int32), y_test.to_numpy(np.int32))

# ============================================================
# 5. MODEL + METRIC FUNCTIONS
# ============================================================
def create_model(input_dimension, optimizer_name, learning_rate, momentum=0.9):
    """Build the 3-class ANN (32->16->softmax). Optimizer is the variable under test."""
    model = Sequential([
        Input(shape=(input_dimension,)),
        Dense(32, activation="relu"),
        Dropout(0.20),
        Dense(16, activation="relu"),
        Dense(3, activation="softmax"),
    ])
    if optimizer_name == "Adam":
        opt = Adam(learning_rate=learning_rate)
    elif optimizer_name == "RMSprop":
        opt = RMSprop(learning_rate=learning_rate)
    elif optimizer_name == "SGD":
        opt = SGD(learning_rate=learning_rate, momentum=momentum)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def calculate_metrics(y_true, probabilities):
    """Macro-averaged metrics so the smallest segment is not ignored."""
    preds = np.argmax(probabilities, axis=1)
    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision_macro": precision_score(y_true, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, preds, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, preds, average="macro", zero_division=0),
    }

# ============================================================
# 6. FIVE CONFIGURATIONS (one legacy baseline + four optimizations)
# ============================================================
configurations = [
    {"run_name": "00_Original_Legacy_SGD", "optimizer": "SGD",
     "learning_rate": 0.10, "momentum": 0.0, "batch_size": BATCH_SIZE,
     "epochs": MAX_EPOCHS, "patience": 10},
    {"run_name": "01_Baseline_Adam", "optimizer": "Adam",
     "learning_rate": 0.001, "momentum": 0.0, "batch_size": BATCH_SIZE,
     "epochs": MAX_EPOCHS, "patience": 10},
    {"run_name": "02_RMSprop", "optimizer": "RMSprop",
     "learning_rate": 0.001, "momentum": 0.0, "batch_size": BATCH_SIZE,
     "epochs": MAX_EPOCHS, "patience": 10},
    {"run_name": "03_SGD_Momentum", "optimizer": "SGD",
     "learning_rate": 0.01, "momentum": 0.9, "batch_size": BATCH_SIZE,
     "epochs": MAX_EPOCHS, "patience": 10},
    {"run_name": "04_Tuned_Adam_LR_0003", "optimizer": "Adam",
     "learning_rate": 0.0003, "momentum": 0.0, "batch_size": BATCH_SIZE,
     "epochs": MAX_EPOCHS, "patience": 10},
]

# ============================================================
# 7. TRAIN + TRACK EACH RUN IN MLflow
# ============================================================
results = []
for cfg in configurations:
    print("\n" + "-" * 65 + f"\nRunning: {cfg['run_name']}\n" + "-" * 65)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    with mlflow.start_run(run_name=cfg["run_name"]) as run:
        model = create_model(X_train_p.shape[1], cfg["optimizer"],
                             cfg["learning_rate"], cfg["momentum"])
        early = EarlyStopping(monitor="val_loss", patience=cfg["patience"],
                              restore_best_weights=True)
        hist = model.fit(X_train_p, y_train_np, validation_data=(X_val_p, y_val_np),
                         epochs=cfg["epochs"], batch_size=cfg["batch_size"],
                         callbacks=[early], verbose=0)
        val_loss, val_acc = model.evaluate(X_val_p, y_val_np, verbose=0)
        val_probs = model.predict(X_val_p, verbose=0)
        m = calculate_metrics(y_val_np, val_probs)

        mlflow.log_params({
            "optimizer": cfg["optimizer"], "learning_rate": cfg["learning_rate"],
            "momentum": cfg["momentum"], "batch_size": cfg["batch_size"],
            "max_epochs": cfg["epochs"], "early_stopping_patience": cfg["patience"],
            "hidden_layer_1": 32, "hidden_layer_2": 16, "dropout_rate": 0.20,
            "activation": "relu", "output_activation": "softmax",
            "loss_function": "sparse_categorical_crossentropy",
            "random_state": RANDOM_STATE, "train_rows": len(X_train),
            "validation_rows": len(X_val), "test_rows": len(X_test),
            "feature_count": X_train_p.shape[1],
        })
        mlflow.log_metrics({
            "validation_loss": float(val_loss), "validation_accuracy": float(val_acc),
            "validation_precision_macro": float(m["precision_macro"]),
            "validation_recall_macro": float(m["recall_macro"]),
            "validation_f1_macro": float(m["f1_macro"]),
            "epochs_completed": len(hist.history["loss"]),
        })
        signature = infer_signature(X_train_p[:10], model.predict(X_train_p[:10], verbose=0))
        model_info = mlflow.tensorflow.log_model(
            model, name="ann_model", signature=signature, input_example=X_train_p[:3])
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / "preprocessor.joblib"
            joblib.dump(preprocessor, p_path)
            mlflow.log_artifact(str(p_path))
        results.append({"run_name": cfg["run_name"], "run_id": run.info.run_id,
                        "model_uri": model_info.model_uri, "optimizer": cfg["optimizer"],
                        "learning_rate": cfg["learning_rate"],
                        "validation_loss": float(val_loss),
                        "validation_accuracy": float(val_acc),
                        "validation_precision_macro": float(m["precision_macro"]),
                        "validation_recall_macro": float(m["recall_macro"]),
                        "validation_f1_macro": float(m["f1_macro"]),
                        "epochs_completed": len(hist.history["loss"])})
        print(f"val_acc={val_acc:.4f} val_f1={m['f1_macro']:.4f} val_loss={val_loss:.4f}")

# ============================================================
# 8. COMPARE RUNS + SAVE COMPARISON CHART
# ============================================================
results_df = pd.DataFrame(results).sort_values(
    by=["validation_f1_macro", "validation_loss"], ascending=[False, True]
).reset_index(drop=True)
results_path = OUTPUT_DIR / "mlflow_experiment_comparison.csv"
results_df.to_csv(results_path, index=False)

plt.figure(figsize=(9, 5))
plt.bar(results_df["run_name"], results_df["validation_f1_macro"],
        color=["#c0392b"] + ["#2980b9"] * (len(results_df) - 1))
plt.ylabel("Validation macro F1"); plt.title("MLflow run comparison: validation macro F1")
plt.xticks(rotation=25, ha="right"); plt.tight_layout()
plt.savefig(OUTPUT_DIR / "optimizer_comparison.png", dpi=120); plt.close()
print("\nEXPERIMENT COMPARISON:\n",
      results_df[["run_name", "optimizer", "learning_rate", "validation_f1_macro",
                  "validation_loss"]].round(4).to_string(index=False))

# ============================================================
# 9. REGISTER THE BEST MODEL
# ============================================================
best = results_df.iloc[0]
registration = mlflow.register_model(model_uri=best["model_uri"],
                                     name=REGISTERED_MODEL_NAME)
print(f"\nRegistered model: {REGISTERED_MODEL_NAME} v{registration.version} "
      f"(from run {best['run_name']})")

# ============================================================
# 10. FINAL HELD-OUT TEST EVALUATION (test never used for selection)
# ============================================================
best_model = mlflow.tensorflow.load_model(best["model_uri"])
test_probs = best_model.predict(X_test_p, verbose=0)
test_m = calculate_metrics(y_test_np, test_probs)
test_loss, test_acc = best_model.evaluate(X_test_p, y_test_np, verbose=0)
test_preds = np.argmax(test_probs, axis=1)
print("\nFINAL TEST-SET EVALUATION:",
      f"loss={test_loss:.4f} acc={test_acc:.4f} "
      f"prec={test_m['precision_macro']:.4f} rec={test_m['recall_macro']:.4f} "
      f"f1={test_m['f1_macro']:.4f}")
print(classification_report(y_test_np, test_preds, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y_test_np, test_preds))

with mlflow.start_run(run_name="05_Final_Test_Evaluation"):
    mlflow.log_params({"selected_model_run": best["run_name"],
                       "registered_model_name": REGISTERED_MODEL_NAME,
                       "registered_model_version": str(registration.version)})
    mlflow.log_metrics({"test_loss": float(test_loss), "test_accuracy": float(test_acc),
                        "test_precision_macro": float(test_m["precision_macro"]),
                        "test_recall_macro": float(test_m["recall_macro"]),
                        "test_f1_macro": float(test_m["f1_macro"])})
    mlflow.log_artifact(str(results_path))

# ============================================================
# 11. SAVE REPRODUCIBILITY FILES
# ============================================================
joblib.dump(preprocessor, OUTPUT_DIR / "best_model_preprocessor.joblib")
pd.DataFrame([{"metric": k, "value": v} for k, v in test_m.items()] +
             [{"metric": "test_loss", "value": float(test_loss)},
              {"metric": "test_accuracy", "value": float(test_acc)}]
             ).to_csv(OUTPUT_DIR / "final_test_metrics.csv", index=False)
print("\nWORKFLOW COMPLETED. Open the MLflow UI to inspect the experiment.")