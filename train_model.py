import pandas as pd
import numpy as np
import warnings
import joblib
# Ignore warnings for a cleaner output
warnings.filterwarnings('ignore')

# Preprocessing & Splitting
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline # Used for numeric pipeline step
from sklearn.base import BaseEstimator, TransformerMixin
from utils import OutlierCapper

# Imbalance Handling (You must install this: pip install imbalanced-learn)
from imblearn.pipeline import Pipeline as ImbPipeline # Use this for the main pipeline
from imblearn.over_sampling import SMOTE

# Model
from sklearn.ensemble import AdaBoostClassifier

# Evaluation (Imported for the optional final check)
from sklearn.metrics import f1_score, accuracy_score

print("Libraries imported successfully.")


# --- 3. Load Data ---
print("\n--- 1. Loading dataset... ---")
try:
    df = pd.read_csv('Lifestyle_and_Health_Risk_Prediction_Synthetic_Dataset.csv')
    print("Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
except FileNotFoundError:
    print("Error: Dataset file not found. Make sure 'Lifestyle_and_Health_Risk_Prediction_Synthetic_Dataset.csv' is in the same folder.")
    exit()

# --- 4. Basic Checks & Imbalance ---
print("\n--- Basic Checks ---")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
balance_perc = df['health_risk'].value_counts(normalize=True) * 100
print(f"Data Balance: {balance_perc['high']:.1f}% High vs {balance_perc['low']:.1f}% Low -> Imbalanced")

# --- 5. Define Features (X/y) and Split Data (CRITICAL FIRST STEP!) ---
print("\n--- 2. Splitting Data (Before Preprocessing) ---")
X = df.drop('health_risk', axis=1)
y = df['health_risk'].map({'low': 0, 'high': 1}) # Target: 0 (Low), 1 (High)

# Split, ensuring imbalance is maintained in both sets via stratify=y
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,    # 20% test set
    random_state=42,  # Reproducibility
    stratify=y
)
print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")

# --- 6. Build Full Preprocessing Pipeline ---
print("\n--- 3. Building Preprocessing Pipeline ---")

# Identify feature names based on TRAINING data to prevent leakage
numeric_features = X_train.select_dtypes(include=np.number).columns
categorical_features = X_train.select_dtypes(include='object').columns

# Create the numeric processing pipeline (Outliers -> Scaling)
# Pass column names to OutlierCapper if needed, or ensure it handles DataFrames
numeric_pipeline = Pipeline(steps=[
    ('capper', OutlierCapper()), # Custom capper handles numpy array output
    ('scaler', StandardScaler())
])

# Create the categorical processing transformer (Encoding)
categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

# Create the main preprocessor using ColumnTransformer
# Ensure OutlierCapper output (numpy) is compatible with StandardScaler input
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_pipeline, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough' # Keep other columns (if any), although none are expected
)
print("Preprocessing pipeline (Capper, Scaler, Encoder) created.")

# --- 7. Define Final Model (Using Tuned Parameters) ---
print("\n--- 4. Defining Final Model (AdaBoost - Tuned) ---")
# These are the best parameters discovered via GridSearchCV in your Colab notebook
final_model = AdaBoostClassifier(
    n_estimators=200,
    learning_rate=1,
    random_state=42
)
print("Final AdaBoost model defined with best parameters (n_estimators=200, learning_rate=1).")

# --- 8. Create and Train the Full Production Pipeline ---
print("\n--- 5. Creating and Training Full Production Pipeline (Preprocessor -> SMOTE -> Model) ---")
# This is the final pipeline object that includes SMOTE for imbalance
production_pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)), # Handle imbalance AFTER preprocessing train data
    ('classifier', final_model)       # Your tuned AdaBoost
])

# Train this final pipeline on the ENTIRE training set (X_train, y_train)
# SMOTE is applied correctly only during this fit step, only on the training data.
production_pipeline.fit(X_train, y_train)
print("Full production pipeline trained successfully on the training data.")

# --- 9. (Optional but Recommended) Quick Evaluation on Test Set ---
# This step validates the pipeline on unseen data before saving.
print("\n--- 6. (Optional) Quick Evaluation on Test Set ---")
try:
    y_pred_test = production_pipeline.predict(X_test)
    test_f1_macro = f1_score(y_test, y_pred_test, average='macro')
    test_accuracy = accuracy_score(y_test, y_pred_test) # Good to see accuracy too
    print(f"Accuracy on Test Set: {test_accuracy:.4f}")
    print(f"F1 Score (Macro) on Test Set: {test_f1_macro:.4f}") # This is your key metric
    # You could also print classification_report(y_test, y_pred_test) here for more detail
except Exception as e:
    print(f"Error during test set evaluation: {e}")

# --- 10. Save the Final Pipeline ---
print("\n--- 7. Saving Final Production Pipeline ---")
# Define the filename consistently
pipeline_filename = 'final_AdaBoost_pipeline.joblib'

# Save the entire trained pipeline object
joblib.dump(production_pipeline, pipeline_filename)
print(f"\n✅✅✅ Process Complete! Final production pipeline saved as '{pipeline_filename}'.")
print("This file contains all steps (Preprocessing, SMOTE, Model) and is ready for the Streamlit app.")

