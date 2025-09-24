import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay, confusion_matrix
import matplotlib.pyplot as plt
import skops.io as sio

# -------------------
# Load the dataset
# -------------------
bank_df = pd.read_csv("kaggle-data/train.csv", nrows=999)

# Drop unnecessary columns (if they exist)
bank_df = bank_df.drop(["CustomerId", "Surname", "RowNumber"], axis=1, errors="ignore")
bank_df = bank_df.sample(frac=1, random_state=42)  # shuffle

# -------------------
# Split features and target
# -------------------
X = bank_df.drop("Exited", axis=1)
y = bank_df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=125
)

# -------------------
# Detect column types dynamically
# -------------------
cat_col = X.select_dtypes(include=["object"]).columns.tolist()
num_col = X.select_dtypes(exclude=["object"]).columns.tolist()

print("Categorical columns:", cat_col)
print("Numerical columns:", num_col)

# -------------------
# Define transformers
# -------------------
numerical_transformer = Pipeline(
    steps=[("imputer", SimpleImputer(strategy="mean")), ("scaler", MinMaxScaler())]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ]
)

# -------------------
# ColumnTransformer
# -------------------
preproc_pipe = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, num_col),
        ("cat", categorical_transformer, cat_col),
    ],
    remainder="drop",   # drop anything not in num_col or cat_col
)

# -------------------
# Model pipeline
# -------------------
KBest = SelectKBest(chi2, k="all")
model = RandomForestClassifier(n_estimators=75, random_state=125)

train_pipe = Pipeline(
    steps=[("KBest", KBest), ("RFmodel", model)]
)

complete_pipe = Pipeline(
    steps=[("preprocessor", preproc_pipe), ("train", train_pipe)]
)

# -------------------
# Train
# -------------------
complete_pipe.fit(X_train, y_train)

# -------------------
# Evaluation
# -------------------
predictions = complete_pipe.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="macro")

print(f"Accuracy: {round(accuracy, 2)*100}% | F1: {round(f1, 2)}")

cm = confusion_matrix(y_test, predictions, labels=complete_pipe.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=complete_pipe.classes_)
disp.plot()
plt.savefig("model_results.png", dpi=120)

with open("metrics.txt", "w") as outfile:
    outfile.write(f"\nAccuracy = {round(accuracy, 2)}, F1 Score = {round(f1, 2)}\n\n")

# -------------------
# Save pipeline
# -------------------
sio.dump(complete_pipe, "bank_pipeline.skops")
