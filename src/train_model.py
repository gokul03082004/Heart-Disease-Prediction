import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib
import os

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/heart.csv")

df["target"] = ((df["HadHeartAttack"] == "Yes") | (df["HadAngina"] == "Yes")).astype(int)
df = df.drop(columns=["HadHeartAttack", "HadAngina"])

X = df.drop(columns=["target"])
y = df["target"]

categorical_features = X.select_dtypes(include=['object']).columns
numeric_features = X.select_dtypes(exclude=['object']).columns

preprocessor = ColumnTransformer(
    [
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

X_processed = preprocessor.fit_transform(X)

oversampler = SMOTE()
X_resampled, y_resampled = oversampler.fit_resample(X_processed, y)

model = XGBClassifier(
    eval_metric="logloss",
    n_estimators=200,
    learning_rate=0.07,
    max_depth=6
)

model.fit(X_resampled, y_resampled)

joblib.dump(model, "models/heart_model.pkl")
joblib.dump(preprocessor, "models/preprocessor.pkl")

y_pred = model.predict(X_processed)
y_prob = model.predict_proba(X_processed)[:, 1]

print("\nClassification Report:\n", classification_report(y, y_pred))
print("\nROC-AUC:", roc_auc_score(y, y_prob))
print("\n✔ Model training completed & saved in models/")
