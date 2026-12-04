from IPython.display import display

import os
import gc
import time
import tempfile
import warnings
import numpy as np
import pandas as pd
import psutil
import joblib
import matplotlib.pyplot as plt

from datasets import load_dataset
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
print("Libraries imported. Random state:", RANDOM_STATE)

dataset = load_dataset("lacg030175/UNSW-NB15", "temporal")

train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()

print("Training partition:", train_df.shape)
print("Testing partition :", test_df.shape)
print("Training columns  :", train_df.columns.tolist())
print("Dataset downloaded automatically.")

display(train_df.head())
print("\nTraining data types:")
display(train_df.dtypes.value_counts().rename_axis("data_type").to_frame("column_count"))
print("\nMissing values (top 15):")
display(train_df.isna().sum().sort_values(ascending=False).head(15).to_frame("missing_count"))
print("\nTraining target distribution:")
display(train_df["label"].value_counts().sort_index().rename(index={0: "Normal", 1: "Attack"}).to_frame("records"))

TARGET = "label"
if TARGET not in train_df.columns or TARGET not in test_df.columns:
    raise ValueError("The downloaded dataset must contain the binary 'label' column.")

train_df = train_df.copy()
test_df = test_df.copy()

for frame in (train_df, test_df):
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame.dropna(subset=[TARGET], inplace=True)
    frame[TARGET] = frame[TARGET].astype(int)
    frame.drop(columns=[c for c in ["attack_cat", "id"] if c in frame.columns], inplace=True)

X_train_raw = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]
X_test_raw = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

                                                                                       
valid_train = y_train.isin([0, 1])
valid_test = y_test.isin([0, 1])
X_train_raw, y_train = X_train_raw.loc[valid_train], y_train.loc[valid_train]
X_test_raw, y_test = X_test_raw.loc[valid_test], y_test.loc[valid_test]
X_test_raw = X_test_raw.reindex(columns=X_train_raw.columns)

print("Train features:", X_train_raw.shape, "| Test features:", X_test_raw.shape)
print("Train labels:", y_train.value_counts().to_dict())
print("Test labels :", y_test.value_counts().to_dict())

numeric_features = X_train_raw.select_dtypes(include=["number", "bool"]).columns.tolist()
categorical_features = [c for c in X_train_raw.columns if c not in numeric_features]

print("Numeric feature count     :", len(numeric_features))
print("Categorical feature count :", len(categorical_features))
print("Categorical columns       :", categorical_features)

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

transformers = []
if numeric_features:
    transformers.append(("numeric", numeric_pipeline, numeric_features))
if categorical_features:
    transformers.append(("categorical", categorical_pipeline, categorical_features))

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop",
    sparse_threshold=1.0
)

X_train_processed = preprocessor.fit_transform(X_train_raw)
X_test_processed = preprocessor.transform(X_test_raw)

                                                                                     
if isinstance(X_train_processed, np.ndarray):
    X_train_processed = np.nan_to_num(X_train_processed, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_processed = np.nan_to_num(X_test_processed, nan=0.0, posinf=0.0, neginf=0.0)

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape :", X_test_processed.shape)
print("Sparse matrix:", hasattr(X_train_processed, "tocsr"))

before_counts = pd.Series(y_train).value_counts().reindex([0, 1], fill_value=0)
before_percentages = (before_counts / before_counts.sum() * 100).round(2)

smote = SMOTE(random_state=RANDOM_STATE)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_processed, y_train)

after_counts = pd.Series(y_train_balanced).value_counts().reindex([0, 1], fill_value=0)
after_percentages = (after_counts / after_counts.sum() * 100).round(2)

balance_comparison = pd.DataFrame({
    "Before SMOTE - Count": before_counts,
    "Before SMOTE - Percentage (%)": before_percentages,
    "After SMOTE - Count": after_counts,
    "After SMOTE - Percentage (%)": after_percentages
})
balance_comparison.index = ["Normal (0)", "Attack (1)"]

print("Class distribution BEFORE balancing:")
display(balance_comparison[["Before SMOTE - Count", "Before SMOTE - Percentage (%)"]])
print("Class distribution AFTER balancing:")
display(balance_comparison[["After SMOTE - Count", "After SMOTE - Percentage (%)"]])
print("Complete before/after comparison:")
display(balance_comparison)

                                                                                                  
fig, ax = plt.subplots(figsize=(9, 4))
balance_percentages = pd.DataFrame({
    "Before SMOTE": before_percentages.values,
    "After SMOTE": after_percentages.values
}, index=["Normal (0)", "Attack (1)"])
balance_percentages.plot(kind="bar", ax=ax, rot=0)
ax.set_title("Training Class Distribution Before and After SMOTE")
ax.set_ylabel("Percentage of training records (%)")
ax.set_ylim(0, 100)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

print("Balanced training shape:", X_train_balanced.shape)
print("Untouched testing shape:", X_test_processed.shape)

results = []
trained_models = {}
process = psutil.Process(os.getpid())

def evaluate_model(model_name, model):
                                                                                    
    gc.collect()
    memory_before_mb = process.memory_info().rss / (1024 ** 2)

    train_start = time.perf_counter()
    model.fit(X_train_balanced, y_train_balanced)
    training_time = time.perf_counter() - train_start

    memory_after_mb = process.memory_info().rss / (1024 ** 2)
    memory_change_mb = max(0.0, memory_after_mb - memory_before_mb)

                                                                  
    _ = model.predict(X_test_processed[:min(1000, X_test_processed.shape[0])])
    repetitions = 5
    prediction_times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        predictions = model.predict(X_test_processed)
        prediction_times.append(time.perf_counter() - start)

    avg_prediction_seconds = float(np.mean(prediction_times))
    latency_ms_per_record = (avg_prediction_seconds / X_test_processed.shape[0]) * 1000

    model_path = os.path.join(tempfile.gettempdir(), f"{model_name.lower().replace(' ', '_')}.joblib")
    joblib.dump(model, model_path, compress=3)
    model_size_mb = os.path.getsize(model_path) / (1024 ** 2)

    row = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "Training Time (s)": training_time,
        "Prediction Time (s)": avg_prediction_seconds,
        "Latency (ms/record)": latency_ms_per_record,
        "Model Size (MB)": model_size_mb,
        "Process Memory Change (MB)": memory_change_mb
    }
    results.append(row)
    trained_models[model_name] = model

    print(f"\n{model_name} evaluation")
    print(classification_report(y_test, predictions, target_names=["Normal", "Attack"], zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
    print(pd.Series(row).to_string())
    return predictions

decision_tree = DecisionTreeClassifier(
    random_state=RANDOM_STATE,
    class_weight=None,
    max_depth=None
)
pred_dt = evaluate_model("Decision Tree", decision_tree)

cm_dt = confusion_matrix(y_test, pred_dt, labels=[0, 1])
disp_dt = ConfusionMatrixDisplay(confusion_matrix=cm_dt, display_labels=["Normal", "Attack"])
disp_dt.plot(cmap="Blues", values_format="d")
plt.title("Decision Tree - Confusion Matrix")
plt.show()

random_forest = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    max_features="sqrt"
)
pred_rf = evaluate_model("Random Forest", random_forest)

xgboost_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1
)
pred_xgb = evaluate_model("XGBoost", xgboost_model)

cm_rf = confusion_matrix(y_test, pred_rf, labels=[0, 1])
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=["Normal", "Attack"])
disp_rf.plot(cmap="Blues", values_format="d")
plt.title("Random Forest - Confusion Matrix")
plt.show()

ada_boost = AdaBoostClassifier(
    n_estimators=150,
    learning_rate=0.5,
    random_state=RANDOM_STATE
)
pred_ada = evaluate_model("AdaBoost", ada_boost)

results_df = pd.DataFrame(results).sort_values(
    by=["F1-score", "Latency (ms/record)"],
    ascending=[False, True]
).reset_index(drop=True)

display(results_df.round(5))
results_df.to_csv("intrusion_detection_model_comparison.csv", index=False)
print("Saved: intrusion_detection_model_comparison.csv")

cm_xgb = confusion_matrix(y_test, pred_xgb, labels=[0, 1])
disp_xgb = ConfusionMatrixDisplay(confusion_matrix=cm_xgb, display_labels=["Normal", "Attack"])
disp_xgb.plot(cmap="Blues", values_format="d")
plt.title("XGBoost - Confusion Matrix")
plt.show()

metric_columns = ["Accuracy", "Precision", "Recall", "F1-score"]
plot_df = results_df.set_index("Model")[metric_columns]
ax = plot_df.plot(kind="bar", figsize=(12, 6), ylim=(0, 1), rot=0)
ax.set_title("Classification Performance Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Machine Learning Model")
ax.grid(axis="y", alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
results_df.set_index("Model")["Training Time (s)"].plot(kind="bar", ax=axes[0], rot=0)
axes[0].set_title("Training Time")
axes[0].set_ylabel("Seconds")
axes[0].grid(axis="y", alpha=0.3)

results_df.set_index("Model")["Latency (ms/record)"].plot(kind="bar", ax=axes[1], rot=0)
axes[1].set_title("Average Prediction Latency")
axes[1].set_ylabel("Milliseconds per record")
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

cm_ada = confusion_matrix(y_test, pred_ada, labels=[0, 1])
disp_ada = ConfusionMatrixDisplay(confusion_matrix=cm_ada, display_labels=["Normal", "Attack"])
disp_ada.plot(cmap="Blues", values_format="d")
plt.title("AdaBoost - Confusion Matrix")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
results_df.set_index("Model")["Model Size (MB)"].plot(kind="bar", ax=axes[0], rot=0)
axes[0].set_title("Serialized Model Size")
axes[0].set_ylabel("MB")
axes[0].grid(axis="y", alpha=0.3)

results_df.set_index("Model")["Process Memory Change (MB)"].plot(kind="bar", ax=axes[1], rot=0)
axes[1].set_title("Approximate Process Memory Change During Training")
axes[1].set_ylabel("MB")
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

expected_models = {"Decision Tree", "Random Forest", "XGBoost", "AdaBoost"}
assert set(trained_models.keys()) == expected_models, "One or more models have not been trained."
assert len(y_test) == X_test_processed.shape[0], "Test feature and label counts do not match."

final_predictions = {
    "Decision Tree": pred_dt,
    "Random Forest": pred_rf,
    "XGBoost": pred_xgb,
    "AdaBoost": pred_ada
}

for model_name, predictions in final_predictions.items():
    assert len(predictions) == len(y_test), f"{model_name}: prediction count does not match test labels."
    assert set(np.unique(predictions)).issubset({0, 1}), f"{model_name}: unexpected prediction labels."
    print(f"\\n===== FINAL TEST REPORT: {model_name} =====")
    print(classification_report(
        y_test, predictions,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        zero_division=0
    ))

assert len(results) == 4, "Expected exactly four model result records."
print("\\nAll final testing checks passed. All four models were evaluated on the same untouched test set.")
display(results_df.round(5))

best_f1 = results_df.loc[results_df["F1-score"].idxmax()]
fastest = results_df.loc[results_df["Latency (ms/record)"].idxmin()]
smallest = results_df.loc[results_df["Model Size (MB)"].idxmin()]

print("Highest F1-score:", best_f1["Model"], "|", round(best_f1["F1-score"], 5))
print("Lowest prediction latency:", fastest["Model"], "|", round(fastest["Latency (ms/record)"], 6), "ms/record")
print("Smallest serialized model:", smallest["Model"], "|", round(smallest["Model Size (MB)"], 5), "MB")
print("\nFull comparison:")
display(results_df.round(5))

import gradio as gr
import json
import time
import numpy as np
import pandas as pd

def detect_intrusion(model_name, input_mode, sample_index, manual_json):

                              
    model = trained_models[model_name]

                        
    if input_mode == "Sample Test Record":
        input_df = X_test_raw.iloc[[int(sample_index)]].copy()

    else:
        try:
            data = json.loads(manual_json)
            input_df = pd.DataFrame([data])
            input_df = input_df.reindex(columns=X_train_raw.columns)
        except Exception as e:
            return f"Invalid input: {str(e)}", "Please provide valid JSON.", "N/A"

    try:
                                                          
        processed = preprocessor.transform(input_df)

                                    
        start = time.perf_counter()
        prediction = model.predict(processed)[0]
        latency = (time.perf_counter() - start) * 1000

                                              
        if hasattr(model, "predict_proba"):
            confidence = np.max(model.predict_proba(processed)[0]) * 100
            confidence_text = f"{confidence:.2f}%"
        else:
            confidence_text = "Not available"

        if prediction == 1:
            result = "⚠️ ATTACK DETECTED"
            details = "Suspicious network traffic detected."
        else:
            result = "✅ NORMAL TRAFFIC"
            details = "No attack detected by the selected model."

        return (
            result,
            f"{details}\nModel: {model_name}\nConfidence: {confidence_text}",
            f"{latency:.4f} ms"
        )

    except Exception as e:
        return "Prediction Error", str(e), "N/A"

                                 
with gr.Blocks(theme=gr.themes.Soft(), title="Network Intrusion Detection System") as demo:

    gr.Markdown("""
    #  Network Intrusion Detection System
    ### Machine Learning Based Cybersecurity Dashboard

    Detect suspicious network traffic using four Machine Learning models.
    """)

    with gr.Row():
        with gr.Column():
            model_choice = gr.Dropdown(
                choices=list(trained_models.keys()),
                value=list(trained_models.keys())[0],
                label="Select Machine Learning Model"
            )

            input_mode = gr.Radio(
                choices=["Sample Test Record", "Manual Input"],
                value="Sample Test Record",
                label="Select Input Method"
            )

            sample_index = gr.Slider(
                minimum=0,
                maximum=len(X_test_raw)-1,
                value=0,
                step=1,
                label="Select Test Dataset Record"
            )

            manual_json = gr.Code(
                language="json",
                label="Enter Network Features in JSON",
                value="{}"
            )

            detect_button = gr.Button(
                " Detect Network Traffic",
                variant="primary"
            )

        with gr.Column():
            prediction_output = gr.Textbox(
                label="Detection Result",
                lines=2
            )

            details_output = gr.Textbox(
                label="Prediction Details",
                lines=4
            )

            latency_output = gr.Textbox(
                label="Prediction Latency"
            )

    detect_button.click(
        fn=detect_intrusion,
        inputs=[
            model_choice,
            input_mode,
            sample_index,
            manual_json
        ],
        outputs=[
            prediction_output,
            details_output,
            latency_output
        ]
    )

    gr.Markdown("""
    ---
    **Models:** Decision Tree | Random Forest | XGBoost | AdaBoost

    **Dataset:** UNSW-NB15

    *Academic Machine Learning Project – Network Intrusion Detection*
    """)

                                                
demo.launch(share=True)
