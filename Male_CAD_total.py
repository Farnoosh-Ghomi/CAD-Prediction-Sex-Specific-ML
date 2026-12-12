#!/usr/bin/env python
# coding: utf-8

# # Correlation Matrix

# In[4]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


# Select independent variables
data = pd.read_csv(r'C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv')
independent_vars = data.drop(columns=["Family_history", "Hypertension","SBP", "DBP", "LDL",'Smoking.statuse','Waist','Weight',
                                      "HDL", "TG", "Chol", "FBS",'CAD','Gender','Height.m','Waist.m','Education.statuse',
                                      'code','Hip.m',"Hip","WSR",'Uric_acid1','Age',"Salad.use", "Salt.use",'Height','Hip',
                                      "High.fat.dairy", "Meat.without.fat","Fried.food"]) 
# Calculate the correlation matrix
correlation_matrix = independent_vars.corr(method='pearson')

# Display the correlation matrix as a heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix Between Independent Variables for Men')
plt.show()


# # SVM Model

# In[7]:


import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_PATH = r"C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

FEATURES = [
    "Family_history",
    "Hypertension",
    "SBP",
    "DBP",
    "LDL",
    "HDL",
    "TG",
    "Chol",
    "FBS",
    "BMI",
    "BSA",
    "WHR",
    "WHtR",
    "ABSI",
    "CI",
    "BAI",
    "AVI",
    "BRI",
    "BFP",
    "BEE",
    "WHHR",
    "WWI",
    "Uric_acid1",
    "Age",
    "Salad.use",
    "Salt.use",
    "High.fat.dairy",
    "Meat.without.fat",
    "Fried.food",
    "Smoking.statuse",
    "Education.statuse",
]

TARGET = "CAD"


# ---------------------------------------------------------------------
# Load data and define predictors and outcome
# ---------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df[TARGET]


# ---------------------------------------------------------------------
# Split the data into training and test sets
# ---------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)


# ---------------------------------------------------------------------
# Define the preprocessing and classification pipeline
# SMOTE and scaling are fitted strictly within each training fold
# ---------------------------------------------------------------------

pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("svm", SVC(probability=True, random_state=RANDOM_STATE)),
    ]
)


# ---------------------------------------------------------------------
# Define the hyperparameter search space
# ---------------------------------------------------------------------

param_grid = {
    "svm__C": [0.1, 1, 10],
    "svm__gamma": ["scale", 0.01, 0.1],
    "svm__kernel": ["rbf"],
}


# ---------------------------------------------------------------------
# Configure stratified cross-validation
# ---------------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# ---------------------------------------------------------------------
# Tune hyperparameters using only the training data
# ---------------------------------------------------------------------

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

grid_search.fit(X_train, y_train)

print("=== Best Hyperparameters ===")
print(grid_search.best_params_)

best_model = grid_search.best_estimator_


# ---------------------------------------------------------------------
# Calculate cross-validation metrics on the training set
# ---------------------------------------------------------------------

scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score),
    "recall": make_scorer(recall_score),
    "f1": make_scorer(f1_score),
    "roc_auc": "roc_auc",
}

cv_results = cross_validate(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
    n_jobs=-1,
)

print(f"\n=== {N_SPLITS}-Fold Cross-Validation Metrics on the Training Set ===")
for metric_name in scoring:
    scores = cv_results[f"test_{metric_name}"]
    print(
        f"{metric_name.capitalize()}: "
        f"{np.mean(scores):.3f} (± {np.std(scores):.3f})"
    )


# ---------------------------------------------------------------------
# Generate out-of-fold predictions for the training set
# ---------------------------------------------------------------------

y_pred_cv = cross_val_predict(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
)

y_prob_cv = cross_val_predict(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
    method="predict_proba",
)[:, 1]


# ---------------------------------------------------------------------
# Evaluate out-of-fold predictions
# ---------------------------------------------------------------------

cv_cm = confusion_matrix(y_train, y_pred_cv)
tn, fp, fn, tp = cv_cm.ravel()

cv_accuracy = accuracy_score(y_train, y_pred_cv)
cv_sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
cv_specificity = tn / (tn + fp) if (tn + fp) else 0.0
cv_auc = roc_auc_score(y_train, y_prob_cv)

print(f"\n=== Confusion Matrix ({N_SPLITS}-Fold CV, Training Set) ===")
print(cv_cm)
print(f"Sensitivity (recall for class 1): {cv_sensitivity:.3f}")
print(f"Specificity (class 0):            {cv_specificity:.3f}")
print(f"Accuracy:                         {cv_accuracy:.3f}")
print(f"ROC AUC:                          {cv_auc:.3f}")

print("\n=== Classification Report (Training Set, Out-of-Fold Predictions) ===")
print(classification_report(y_train, y_pred_cv))


# ---------------------------------------------------------------------
# Evaluate the selected model on the held-out test set
# ---------------------------------------------------------------------

y_pred_test = best_model.predict(X_test)
y_prob_test = best_model.predict_proba(X_test)[:, 1]

test_cm = confusion_matrix(y_test, y_pred_test)
tn, fp, fn, tp = test_cm.ravel()

test_accuracy = accuracy_score(y_test, y_pred_test)
test_sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
test_specificity = tn / (tn + fp) if (tn + fp) else 0.0
test_auc = roc_auc_score(y_test, y_prob_test)

print("\n=== Final Evaluation on the Held-Out Test Set ===")
print("Confusion matrix:")
print(test_cm)
print(f"Sensitivity: {test_sensitivity:.3f}")
print(f"Specificity: {test_specificity:.3f}")
print(f"Accuracy:    {test_accuracy:.3f}")
print(f"ROC AUC:     {test_auc:.3f}")

print("\n=== Classification Report (Test Set) ===")
print(classification_report(y_test, y_pred_test))


# # RF Model

# In[8]:


import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_PATH = r"C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

FEATURES = [
    "Family_history",
    "Hypertension",
    "SBP",
    "DBP",
    "LDL",
    "HDL",
    "TG",
    "Chol",
    "FBS",
    "BMI",
    "BSA",
    "WHR",
    "WHtR",
    "ABSI",
    "CI",
    "BAI",
    "AVI",
    "BRI",
    "BFP",
    "BEE",
    "WHHR",
    "WWI",
    "Uric_acid1",
    "Age",
    "Salad.use",
    "Salt.use",
    "High.fat.dairy",
    "Meat.without.fat",
    "Fried.food",
    "Smoking.statuse",
    "Education.statuse",
]

TARGET = "CAD"


# ---------------------------------------------------------------------
# Load data and define predictors and outcome
# ---------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df[TARGET]


# ---------------------------------------------------------------------
# Split the data into training and test sets
# ---------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)


# ---------------------------------------------------------------------
# Define the preprocessing and classification pipeline
# SMOTE and scaling are fitted within each training fold
# ---------------------------------------------------------------------

pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE)),
    ]
)


# ---------------------------------------------------------------------
# Define the hyperparameter search space
# ---------------------------------------------------------------------

param_grid = {
    "rf__n_estimators": [100, 200],
    "rf__max_depth": [None, 5, 10],
    "rf__min_samples_split": [2, 5],
}


# ---------------------------------------------------------------------
# Configure stratified cross-validation
# ---------------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# ---------------------------------------------------------------------
# Tune hyperparameters using only the training data
# ---------------------------------------------------------------------

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

grid_search.fit(X_train, y_train)

print("=== Best Hyperparameters ===")
print(grid_search.best_params_)

best_model = grid_search.best_estimator_


# ---------------------------------------------------------------------
# Calculate cross-validation metrics on the training set
# ---------------------------------------------------------------------

scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score),
    "recall": make_scorer(recall_score),
    "f1": make_scorer(f1_score),
    "roc_auc": "roc_auc",
}

cv_results = cross_validate(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
    n_jobs=-1,
)

print(f"\n=== {N_SPLITS}-Fold Cross-Validation Metrics on the Training Set ===")
for metric_name in scoring:
    scores = cv_results[f"test_{metric_name}"]
    print(
        f"{metric_name.capitalize()}: "
        f"{np.mean(scores):.3f} (± {np.std(scores):.3f})"
    )


# ---------------------------------------------------------------------
# Generate out-of-fold predictions for the training set
# ---------------------------------------------------------------------

y_pred_cv = cross_val_predict(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
)

y_prob_cv = cross_val_predict(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
    method="predict_proba",
)[:, 1]


# ---------------------------------------------------------------------
# Evaluate out-of-fold predictions
# ---------------------------------------------------------------------

cv_cm = confusion_matrix(y_train, y_pred_cv)
tn, fp, fn, tp = cv_cm.ravel()

cv_accuracy = accuracy_score(y_train, y_pred_cv)
cv_sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
cv_specificity = tn / (tn + fp) if (tn + fp) else 0.0
cv_auc = roc_auc_score(y_train, y_prob_cv)

print(f"\n=== Confusion Matrix ({N_SPLITS}-Fold CV, Training Set) ===")
print(cv_cm)
print(f"Sensitivity (recall for class 1): {cv_sensitivity:.3f}")
print(f"Specificity (class 0):            {cv_specificity:.3f}")
print(f"Accuracy:                         {cv_accuracy:.3f}")
print(f"ROC AUC:                          {cv_auc:.3f}")

print("\n=== Classification Report (Training Set, Out-of-Fold Predictions) ===")
print(classification_report(y_train, y_pred_cv))


# ---------------------------------------------------------------------
# Evaluate the selected model on the held-out test set
# ---------------------------------------------------------------------

y_pred_test = best_model.predict(X_test)
y_prob_test = best_model.predict_proba(X_test)[:, 1]

test_cm = confusion_matrix(y_test, y_pred_test)
tn, fp, fn, tp = test_cm.ravel()

test_accuracy = accuracy_score(y_test, y_pred_test)
test_sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
test_specificity = tn / (tn + fp) if (tn + fp) else 0.0
test_auc = roc_auc_score(y_test, y_prob_test)

print("\n=== Final Evaluation on the Held-Out Test Set ===")
print("Confusion matrix:")
print(test_cm)
print(f"Sensitivity: {test_sensitivity:.3f}")
print(f"Specificity: {test_specificity:.3f}")
print(f"Accuracy:    {test_accuracy:.3f}")
print(f"ROC AUC:     {test_auc:.3f}")

print("\n=== Classification Report (Test Set) ===")
print(classification_report(y_test, y_pred_test))


# # DT Model

# In[11]:


import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_PATH = r"C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

FEATURES = [
    "Family_history",
    "Hypertension",
    "SBP",
    "DBP",
    "LDL",
    "HDL",
    "TG",
    "Chol",
    "FBS",
    "BMI",
    "BSA",
    "WHR",
    "WHtR",
    "ABSI",
    "CI",
    "BAI",
    "AVI",
    "BRI",
    "BFP",
    "BEE",
    "WHHR",
    "WWI",
    "Uric_acid1",
    "Age",
    "Salad.use",
    "Salt.use",
    "High.fat.dairy",
    "Meat.without.fat",
    "Fried.food",
    "Smoking.statuse",
    "Education.statuse",
]

TARGET = "CAD"


# ---------------------------------------------------------------------
# Load data and define predictors and outcome
# ---------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df[TARGET]


# ---------------------------------------------------------------------
# Split the data into training and test sets
# ---------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)


# ---------------------------------------------------------------------
# Define the preprocessing and classification pipeline
# SMOTE and scaling are fitted within each training fold
# ---------------------------------------------------------------------

pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ]
)


# ---------------------------------------------------------------------
# Define the hyperparameter search space
# ---------------------------------------------------------------------

param_grid = {
    "dt__max_depth": [None, 5, 10],
    "dt__min_samples_split": [2, 5, 10],
    "dt__min_samples_leaf": [1, 2, 5],
}


# ---------------------------------------------------------------------
# Configure stratified cross-validation
# ---------------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# ---------------------------------------------------------------------
# Tune hyperparameters using only the training data
# ---------------------------------------------------------------------

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

grid_search.fit(X_train, y_train)

print("=== Best Hyperparameters ===")
print(grid_search.best_params_)

best_model = grid_search.best_estimator_


# ---------------------------------------------------------------------
# Calculate cross-validation metrics on the training set
# ---------------------------------------------------------------------

scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score),
    "recall": make_scorer(recall_score),
    "f1": make_scorer(f1_score),
    "roc_auc": "roc_auc",
}

cv_results = cross_validate(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
    n_jobs=-1,
)

print(f"\n=== {N_SPLITS}-Fold Cross-Validation Metrics on the Training Set ===")
for metric_name in scoring:
    scores = cv_results[f"test_{metric_name}"]
    print(
        f"{metric_name.capitalize()}: "
        f"{np.mean(scores):.3f} (± {np.std(scores):.3f})"
    )


# ---------------------------------------------------------------------
# Generate out-of-fold predictions for the training set
# ---------------------------------------------------------------------

y_pred_cv = cross_val_predict(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
)

y_prob_cv = cross_val_predict(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
    method="predict_proba",
)[:, 1]


# ---------------------------------------------------------------------
# Evaluate out-of-fold predictions
# ---------------------------------------------------------------------

cv_cm = confusion_matrix(y_train, y_pred_cv)
tn, fp, fn, tp = cv_cm.ravel()

cv_accuracy = accuracy_score(y_train, y_pred_cv)
cv_sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
cv_specificity = tn / (tn + fp) if (tn + fp) else 0.0
cv_auc = roc_auc_score(y_train, y_prob_cv)

print(f"\n=== Confusion Matrix ({N_SPLITS}-Fold CV, Training Set) ===")
print(cv_cm)
print(f"Sensitivity (recall for class 1): {cv_sensitivity:.3f}")
print(f"Specificity (class 0):            {cv_specificity:.3f}")
print(f"Accuracy:                         {cv_accuracy:.3f}")
print(f"ROC AUC:                          {cv_auc:.3f}")

print("\n=== Classification Report (Training Set, Out-of-Fold Predictions) ===")
print(classification_report(y_train, y_pred_cv))


# ---------------------------------------------------------------------
# Evaluate the selected model on the held-out test set
# ---------------------------------------------------------------------

y_pred_test = best_model.predict(X_test)
y_prob_test = best_model.predict_proba(X_test)[:, 1]

test_cm = confusion_matrix(y_test, y_pred_test)
tn, fp, fn, tp = test_cm.ravel()

test_accuracy = accuracy_score(y_test, y_pred_test)
test_sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
test_specificity = tn / (tn + fp) if (tn + fp) else 0.0
test_auc = roc_auc_score(y_test, y_prob_test)

print("\n=== Final Evaluation on the Held-Out Test Set ===")
print("Confusion matrix:")
print(test_cm)
print(f"Sensitivity: {test_sensitivity:.3f}")
print(f"Specificity: {test_specificity:.3f}")
print(f"Accuracy:    {test_accuracy:.3f}")
print(f"ROC AUC:     {test_auc:.3f}")

print("\n=== Classification Report (Test Set) ===")
print(classification_report(y_test, y_pred_test))


# # KNN Model

# In[12]:


import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_PATH = r"C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

FEATURES = [
    "Family_history",
    "Hypertension",
    "SBP",
    "DBP",
    "LDL",
    "HDL",
    "TG",
    "Chol",
    "FBS",
    "BMI",
    "BSA",
    "WHR",
    "WHtR",
    "ABSI",
    "CI",
    "BAI",
    "AVI",
    "BRI",
    "BFP",
    "BEE",
    "WHHR",
    "WWI",
    "Uric_acid1",
    "Age",
    "Salad.use",
    "Salt.use",
    "High.fat.dairy",
    "Meat.without.fat",
    "Fried.food",
    "Smoking.statuse",
    "Education.statuse",
]

TARGET = "CAD"


# ---------------------------------------------------------------------
# Load data and define predictors and outcome
# ---------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df[TARGET]


# ---------------------------------------------------------------------
# Split the data into training and test sets
# ---------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)


# ---------------------------------------------------------------------
# Define the preprocessing and classification pipeline
# SMOTE and scaling are fitted within each training fold
# ---------------------------------------------------------------------

pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ]
)


# ---------------------------------------------------------------------
# Define the hyperparameter search space
# ---------------------------------------------------------------------

param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}


# ---------------------------------------------------------------------
# Configure stratified cross-validation
# ---------------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# ---------------------------------------------------------------------
# Tune hyperparameters using only the training data
# ---------------------------------------------------------------------

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

grid_search.fit(X_train, y_train)

print("=== Best Hyperparameters ===")
print(grid_search.best_params_)

best_model = grid_search.best_estimator_


# ---------------------------------------------------------------------
# Calculate cross-validation metrics on the training set
# ---------------------------------------------------------------------

scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score),
    "recall": make_scorer(recall_score),
    "f1": make_scorer(f1_score),
    "roc_auc": "roc_auc",
}

cv_results = cross_validate(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
    n_jobs=-1,
)

print(f"\n=== {N_SPLITS}-Fold Cross-Validation Metrics on the Training Set ===")
for metric_name in scoring:
    scores = cv_results[f"test_{metric_name}"]
    print(
        f"{metric_name.capitalize()}: "
        f"{np.mean(scores):.3f} (± {np.std(scores):.3f})"
    )


# ---------------------------------------------------------------------
# Generate out-of-fold predictions for the training set
# ---------------------------------------------------------------------

y_pred_cv = cross_val_predict(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
)

y_prob_cv = cross_val_predict(
    estimator=best_model,
    X=X_train,
    y=y_train,
    cv=cv,
    method="predict_proba",
)[:, 1]


# ---------------------------------------------------------------------
# Evaluate out-of-fold predictions
# ---------------------------------------------------------------------

cv_cm = confusion_matrix(y_train, y_pred_cv)
tn, fp, fn, tp = cv_cm.ravel()

cv_accuracy = accuracy_score(y_train, y_pred_cv)
cv_sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
cv_specificity = tn / (tn + fp) if (tn + fp) else 0.0
cv_auc = roc_auc_score(y_train, y_prob_cv)

print(f"\n=== Confusion Matrix ({N_SPLITS}-Fold CV, Training Set) ===")
print(cv_cm)
print(f"Sensitivity (recall for class 1): {cv_sensitivity:.3f}")
print(f"Specificity (class 0):            {cv_specificity:.3f}")
print(f"Accuracy:                         {cv_accuracy:.3f}")
print(f"ROC AUC:                          {cv_auc:.3f}")

print("\n=== Classification Report (Training Set, Out-of-Fold Predictions) ===")
print(classification_report(y_train, y_pred_cv))


# ---------------------------------------------------------------------
# Evaluate the selected model on the held-out test set
# ---------------------------------------------------------------------

y_pred_test = best_model.predict(X_test)
y_prob_test = best_model.predict_proba(X_test)[:, 1]

test_cm = confusion_matrix(y_test, y_pred_test)
tn, fp, fn, tp = test_cm.ravel()

test_accuracy = accuracy_score(y_test, y_pred_test)
test_sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
test_specificity = tn / (tn + fp) if (tn + fp) else 0.0
test_auc = roc_auc_score(y_test, y_prob_test)

print("\n=== Final Evaluation on the Held-Out Test Set ===")
print("Confusion matrix:")
print(test_cm)
print(f"Sensitivity: {test_sensitivity:.3f}")
print(f"Specificity: {test_specificity:.3f}")
print(f"Accuracy:    {test_accuracy:.3f}")
print(f"ROC AUC:     {test_auc:.3f}")

print("\n=== Classification Report (Test Set) ===")
print(classification_report(y_test, y_pred_test))


# # Naive Bayes Model

# In[13]:


import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler


# Load the dataset
df = pd.read_csv(r"C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv")

# Define features and target
X = df[
    [
        "Family_history",
        "Hypertension",
        "SBP",
        "DBP",
        "LDL",
        "HDL",
        "TG",
        "Chol",
        "FBS",
        "BMI",
        "BSA",
        "WHR",
        "WHtR",
        "ABSI",
        "CI",
        "BAI",
        "AVI",
        "BRI",
        "BFP",
        "BEE",
        "WHHR",
        "WWI",
        "Uric_acid1",
        "Age",
        "Salad.use",
        "Salt.use",
        "High.fat.dairy",
        "Meat.without.fat",
        "Fried.food",
        "Smoking.statuse",
        "Education.statuse",
    ]
]
y = df["CAD"]

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Create a pipeline with SMOTE, scaling, and Gaussian Naive Bayes
pipeline = Pipeline(
    [
        ("smote", SMOTE(random_state=42)),
        ("scaler", StandardScaler()),
        ("nb", GaussianNB()),
    ]
)

# Define the hyperparameter grid
param_grid = {
    "nb__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
}

# Configure stratified cross-validation
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Set up GridSearchCV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=kfold,
    n_jobs=-1,
)

# Fit GridSearchCV on the training data
grid_search.fit(X_train, y_train)

print("=== Best Parameters Found ===")
print(grid_search.best_params_)

nb_model = grid_search.best_estimator_

# Define evaluation metrics
scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score),
    "recall": make_scorer(recall_score),
    "f1": make_scorer(f1_score),
    "roc_auc": "roc_auc",
}

# Calculate cross-validation metrics on the training set
cv_results = cross_validate(
    estimator=nb_model,
    X=X_train,
    y=y_train,
    cv=kfold,
    scoring=scoring,
    return_train_score=False,
    n_jobs=-1,
)

print("\n=== Cross-Validation (5-Fold) Metrics on Training Set ===")
for metric in scoring:
    mean_score = np.mean(cv_results[f"test_{metric}"])
    std_score = np.std(cv_results[f"test_{metric}"])
    print(f"{metric.capitalize()} = {mean_score:.3f} (± {std_score:.3f})")

# Generate cross-validated predictions for the training set
y_pred_cv = cross_val_predict(nb_model, X_train, y_train, cv=kfold)
y_prob_cv = cross_val_predict(
    nb_model,
    X_train,
    y_train,
    cv=kfold,
    method="predict_proba",
)[:, 1]

# Calculate training-set metrics
cm = confusion_matrix(y_train, y_pred_cv)
tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y_train, y_pred_cv)
sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
specificity = tn / (tn + fp) if (tn + fp) else 0.0
auc = roc_auc_score(y_train, y_prob_cv)

print("\n=== Confusion Matrix (5-Fold, Training Set) ===")
print(cm)
print(f"Sensitivity (Recall, class=1) = {sensitivity:.3f}")
print(f"Specificity (class=0)         = {specificity:.3f}")
print(f"Accuracy                       = {accuracy:.3f}")
print(f"AUC                            = {auc:.3f}")

print("\nClassification Report (5-Fold CV on Training):")
print(classification_report(y_train, y_pred_cv))

# Evaluate the model on the test set
y_pred_test = nb_model.predict(X_test)
y_prob_test = nb_model.predict_proba(X_test)[:, 1]

test_cm = confusion_matrix(y_test, y_pred_test)
tn_t, fp_t, fn_t, tp_t = test_cm.ravel()

test_acc = accuracy_score(y_test, y_pred_test)
test_sens = tp_t / (tp_t + fn_t) if (tp_t + fn_t) else 0.0
test_spec = tn_t / (tn_t + fp_t) if (tn_t + fp_t) else 0.0
test_auc = roc_auc_score(y_test, y_prob_test)

print("\n=== Final Evaluation on Test Set ===")
print("Confusion Matrix (Test):")
print(test_cm)
print(f"Sensitivity = {test_sens:.3f}")
print(f"Specificity = {test_spec:.3f}")
print(f"Accuracy    = {test_acc:.3f}")
print(f"AUC         = {test_auc:.3f}")

print("\nClassification Report (Test):")
print(classification_report(y_test, y_pred_test))


# # ANN Model

# In[ ]:


import numpy as np
import pandas as pd

# Required libraries
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     GridSearchCV, cross_validate, cross_val_predict)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report,
                             make_scorer, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)

# Keras/ANN libraries
from scikeras.wrappers import KerasClassifier
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input

# SMOTE and Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

import matplotlib.pyplot as plt

# -----------------------------
# 1) Load data
df = pd.read_csv(r"C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv")

X = df[[
    "Family_history","Hypertension","SBP","DBP","LDL","HDL","TG","Chol","FBS",
    "BMI","BSA","WHR","WHtR","ABSI","CI","BAI","AVI","BRI","BFP","BEE",
    "WHHR","WWI","Uric_acid1","Age","Salad.use","Salt.use","High.fat.dairy",
    "Meat.without.fat","Fried.food","Smoking.statuse","Education.statuse"
]]
y = df['CAD']

# -----------------------------
# 2) Split the data into Train/Test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# 3) Define the ANN model builder function (compatible with SciKeras meta)
def create_model(
    meta,
    n_hidden=1,        # Number of hidden layers
    n_neurons=32,      # Number of neurons per hidden layer
    learning_rate=0.001,
    dropout_rate=0.0,
    activation="relu"
):
    """
    Function that returns a Keras Sequential model.
    """
    model = Sequential()
    
    # First input/hidden layer using meta for automatic feature count inference
    model.add(Input(shape=(meta["n_features_in_"],)))
    model.add(Dense(n_neurons, activation=activation))
    if dropout_rate > 0:
        model.add(Dropout(dropout_rate))
    
    # If n_hidden > 1, add additional layers:
    for _ in range(n_hidden - 1):
        model.add(Dense(n_neurons, activation=activation))
        if dropout_rate > 0:
            model.add(Dropout(dropout_rate))
    
    # Output layer (binary classification => 1 neuron with sigmoid)
    model.add(Dense(1, activation="sigmoid"))
    
    # Compile the model
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(loss="binary_crossentropy", optimizer=optimizer, metrics=["accuracy"])
    return model

# -----------------------------
# 4) Wrap the model with KerasClassifier
ann_clf = KerasClassifier(
    model=create_model,
    epochs=20,           # Number of epochs
    batch_size=32,       # Batch size
    verbose=0,           # Suppress training logs
    random_state=42
)

# -----------------------------
# 5) Create an imblearn Pipeline to prevent Data Leakage
# SMOTE and StandardScaler will be fitted strictly within each training fold
pipeline = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('scaler', StandardScaler()),
    ('ann', ann_clf)
])

# -----------------------------
# 6) Define neural network parameters for grid search (prefixed with 'ann__')
param_grid = {
    "ann__model__n_hidden": [1, 2],
    "ann__model__n_neurons": [16, 32, 64],
    "ann__model__learning_rate": [1e-3, 1e-4],
    "ann__model__dropout_rate": [0.0, 0.2],
    "ann__model__activation": ["relu", "tanh"],
    "ann__epochs": [20, 40],
    "ann__batch_size": [32, 64]
}

# StratifiedKFold
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Custom scorer for AUC to handle probabilities correctly
def auc_scorer(y_true, y_pred):
    return roc_auc_score(y_true, y_pred)

scoring = {
    'accuracy': make_scorer(accuracy_score),
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0),
    'f1': make_scorer(f1_score, zero_division=0),
    'roc_auc': make_scorer(auc_scorer, needs_proba=True)
}

# -----------------------------
# 7) Build GridSearchCV using the Pipeline
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring=scoring,
    refit="f1",   # Refit using F1 score
    cv=kfold,
    n_jobs=1,     # n_jobs=1 ensures TensorFlow stability during search
    error_score="raise"
)

# Fit on raw training data (SMOTE and scaling will be applied fold-wise safely)
grid_search.fit(X_train, y_train)

print("=== Best Parameters Found ===")
print(grid_search.best_params_)
print(f"Best mean CV F1 = {grid_search.best_score_:.3f}")

ann_model = grid_search.best_estimator_

# -----------------------------
# 8) Calculate cross-validation metrics using best estimator on raw X_train/y_train
cv_results = cross_validate(
    estimator=ann_model,
    X=X_train,
    y=y_train,
    cv=kfold,
    scoring=scoring,
    return_train_score=False,
    n_jobs=1
)

print("\n=== Cross-Validation (5-Fold) Metrics on Training Set (Leakage-Free Pipeline) ===")
for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
    mean_score = np.mean(cv_results[f'test_{metric}'])
    std_score = np.std(cv_results[f'test_{metric}'])
    print(f"{metric.capitalize()} = {mean_score:.3f} (± {std_score:.3f})")

y_pred_cv = cross_val_predict(ann_model, X_train, y_train, cv=kfold, n_jobs=1)

y_prob_cv = cross_val_predict(ann_model, X_train, y_train, cv=kfold, method='predict_proba', n_jobs=1)
if y_prob_cv.ndim == 2 and y_prob_cv.shape[1] == 2:
    y_prob_cv = y_prob_cv[:, 1]
else:
    y_prob_cv = y_prob_cv[:, 0]

train_auc_cv = roc_auc_score(y_train, y_prob_cv)

cm = confusion_matrix(y_train, y_pred_cv)
tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y_train, y_pred_cv)
sensitivity = tp / (tp + fn) if (tp+fn) else 0.0
specificity = tn / (tn + fp) if (tn+fp) else 0.0

print("\n=== Confusion Matrix (5-Fold CV) ===")
print(cm)
print(f"Sensitivity (Recall, class=1) = {sensitivity:.3f}")
print(f"Specificity (class=0)         = {specificity:.3f}")
print(f"Accuracy                       = {accuracy:.3f}")
print(f"AUC (Cross-Validation)         = {train_auc_cv:.3f}")

print("\nClassification Report (5-Fold CV):")
print(classification_report(y_train, y_pred_cv, zero_division=0))

# -----------------------------
# 9) Final Evaluation on Untouched Test Set
y_pred_test = ann_model.predict(X_test)

y_prob_test = ann_model.predict_proba(X_test)
if y_prob_test.ndim == 2 and y_prob_test.shape[1] == 2:
    y_prob_test = y_prob_test[:, 1]
else:
    y_prob_test = y_prob_test[:, 0]

test_cm = confusion_matrix(y_test, y_pred_test)
tn_t, fp_t, fn_t, tp_t = test_cm.ravel()
test_acc = accuracy_score(y_test, y_pred_test)
test_sens = tp_t / (tp_t + fn_t) if (tp_t+fn_t) else 0.0
test_spec = tn_t / (tn_t + fp_t) if (tn_t+fp_t) else 0.0
test_auc = roc_auc_score(y_test, y_prob_test)

print("\n=== Final Evaluation on Test Set ===")
print("Confusion Matrix (Test):")
print(test_cm)
print(f"Sensitivity = {test_sens:.3f}")
print(f"Specificity = {test_spec:.3f}")
print(f"Accuracy    = {test_acc:.3f}")
print(f"AUC         = {test_auc:.3f}")
print("\nClassification Report (Test):")
print(classification_report(y_test, y_pred_test, zero_division=0))


# # ROC_Curve

# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_curve, roc_auc_score

# =====================================================================
# CONFIGURATION
# =====================================================================

DATA_PATH = "Male.CAD.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

FEATURES = [
    "Family_history",
    "Hypertension",
    "SBP",
    "DBP",
    "LDL",
    "HDL",
    "TG",
    "Chol",
    "FBS",
    "BMI",
    "BSA",
    "WHR",
    "WHtR",
    "ABSI",
    "CI",
    "BAI",
    "AVI",
    "BRI",
    "BFP",
    "BEE",
    "WHHR",
    "WWI",
    "Uric_acid1",
    "Age",
    "Salad.use",
    "Salt.use",
    "High.fat.dairy",
    "Meat.without.fat",
    "Fried.food",
    "Smoking.statuse",
    "Education.statuse",
]

TARGET = "CAD"

# =====================================================================
# LOAD DATA AND SPLIT
# =====================================================================

DATA_PATH   = r"C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv" 
df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

# =====================================================================
# DICTIONARY TO STORE ROC DATA
# =====================================================================

roc_data = {}

# =====================================================================
# 1. SVM MODEL
# =====================================================================

print("=" * 70)
print("Training SVM...")
print("=" * 70)

svm_pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("svm", SVC(probability=True, random_state=RANDOM_STATE)),
    ]
)

svm_param_grid = {
    "svm__C": [0.1, 1, 10],
    "svm__gamma": ["scale", 0.01, 0.1],
    "svm__kernel": ["rbf"],
}

svm_grid_search = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=svm_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

svm_grid_search.fit(X_train, y_train)
svm_best_model = svm_grid_search.best_estimator_
print(f"Best params: {svm_grid_search.best_params_}")

svm_y_prob_test = svm_best_model.predict_proba(X_test)[:, 1]
svm_auc = roc_auc_score(y_test, svm_y_prob_test)
svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_y_prob_test)

roc_data["SVM"] = {
    "fpr": svm_fpr,
    "tpr": svm_tpr,
    "auc": svm_auc
}

print(f"✓ SVM AUC (Test Set): {svm_auc:.4f}\n")

# =====================================================================
# 2. RANDOM FOREST MODEL
# =====================================================================

print("=" * 70)
print("Training Random Forest...")
print("=" * 70)

rf_pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE)),
    ]
)

rf_param_grid = {
    "rf__n_estimators": [100, 200],
    "rf__max_depth": [None, 5, 10],
    "rf__min_samples_split": [2, 5],
}

rf_grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

rf_grid_search.fit(X_train, y_train)
rf_best_model = rf_grid_search.best_estimator_
print(f"Best params: {rf_grid_search.best_params_}")

rf_y_prob_test = rf_best_model.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_y_prob_test)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_y_prob_test)

roc_data["Random Forest"] = {
    "fpr": rf_fpr,
    "tpr": rf_tpr,
    "auc": rf_auc
}

print(f"✓ Random Forest AUC (Test Set): {rf_auc:.4f}\n")

# =====================================================================
# 3. DECISION TREE MODEL
# =====================================================================

print("=" * 70)
print("Training Decision Tree...")
print("=" * 70)

dt_pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ]
)

dt_param_grid = {
    "dt__max_depth": [None, 5, 10],
    "dt__min_samples_split": [2, 5, 10],
    "dt__min_samples_leaf": [1, 2, 5],
}

dt_grid_search = GridSearchCV(
    estimator=dt_pipeline,
    param_grid=dt_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

dt_grid_search.fit(X_train, y_train)
dt_best_model = dt_grid_search.best_estimator_
print(f"Best params: {dt_grid_search.best_params_}")

dt_y_prob_test = dt_best_model.predict_proba(X_test)[:, 1]
dt_auc = roc_auc_score(y_test, dt_y_prob_test)
dt_fpr, dt_tpr, _ = roc_curve(y_test, dt_y_prob_test)

roc_data["Decision Tree"] = {
    "fpr": dt_fpr,
    "tpr": dt_tpr,
    "auc": dt_auc
}

print(f"✓ Decision Tree AUC (Test Set): {dt_auc:.4f}\n")

# =====================================================================
# 4. KNN MODEL
# =====================================================================

print("=" * 70)
print("Training KNN...")
print("=" * 70)

knn_pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ]
)

knn_param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}

knn_grid_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=knn_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

knn_grid_search.fit(X_train, y_train)
knn_best_model = knn_grid_search.best_estimator_
print(f"Best params: {knn_grid_search.best_params_}")

knn_y_prob_test = knn_best_model.predict_proba(X_test)[:, 1]
knn_auc = roc_auc_score(y_test, knn_y_prob_test)
knn_fpr, knn_tpr, _ = roc_curve(y_test, knn_y_prob_test)

roc_data["KNN"] = {
    "fpr": knn_fpr,
    "tpr": knn_tpr,
    "auc": knn_auc
}

print(f"✓ KNN AUC (Test Set): {knn_auc:.4f}\n")

# =====================================================================
# 5. NAIVE BAYES MODEL
# =====================================================================

print("=" * 70)
print("Training Naive Bayes...")
print("=" * 70)

nb_pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("nb", GaussianNB()),
    ]
)

nb_param_grid = {
    "nb__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
}

nb_grid_search = GridSearchCV(
    estimator=nb_pipeline,
    param_grid=nb_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

nb_grid_search.fit(X_train, y_train)
nb_best_model = nb_grid_search.best_estimator_
print(f"Best params: {nb_grid_search.best_params_}")

nb_y_prob_test = nb_best_model.predict_proba(X_test)[:, 1]
nb_auc = roc_auc_score(y_test, nb_y_prob_test)
nb_fpr, nb_tpr, _ = roc_curve(y_test, nb_y_prob_test)

roc_data["Naive Bayes"] = {
    "fpr": nb_fpr,
    "tpr": nb_tpr,
    "auc": nb_auc
}

print(f"✓ Naive Bayes AUC (Test Set): {nb_auc:.4f}\n")

# =====================================================================
# 6. ANN MODEL (MLPClassifier)
# =====================================================================

print("=" * 70)
print("Training ANN...")
print("=" * 70)

ann_pipeline = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("ann", MLPClassifier(random_state=RANDOM_STATE, max_iter=500)),
    ]
)

ann_param_grid = {
    "ann__hidden_layer_sizes": [(64, 32), (128, 64), (64,)],
    "ann__activation": ["relu"],
    "ann__alpha": [0.0001, 0.001],
    "ann__learning_rate_init": [0.001, 0.01],
}

ann_grid_search = GridSearchCV(
    estimator=ann_pipeline,
    param_grid=ann_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

ann_grid_search.fit(X_train, y_train)
ann_best_model = ann_grid_search.best_estimator_
print(f"Best params: {ann_grid_search.best_params_}")

ann_y_prob_test = ann_best_model.predict_proba(X_test)[:, 1]
ann_auc = roc_auc_score(y_test, ann_y_prob_test)
ann_fpr, ann_tpr, _ = roc_curve(y_test, ann_y_prob_test)

roc_data["ANN"] = {
    "fpr": ann_fpr,
    "tpr": ann_tpr,
    "auc": ann_auc
}

print(f"✓ ANN AUC (Test Set): {ann_auc:.4f}\n")

# =====================================================================
# PLOT ROC CURVES
# =====================================================================

print("=" * 70)
print("Plotting ROC Curves...")
print("=" * 70)

plt.figure(figsize=(10, 8))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

for idx, (model_name, data) in enumerate(roc_data.items()):
    plt.plot(
        data["fpr"],
        data["tpr"],
        label=f'{model_name} (AUC = {data["auc"]:.4f})',
        color=colors[idx],
        linewidth=2
    )

# Plot diagonal (random classifier)
plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Guess (AUC = 0.50)')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
plt.title('ROC Curves for Male (Test Set)', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =====================================================================
# PRINT SUMMARY TABLE
# =====================================================================

print("\n" + "=" * 70)
print("SUMMARY: AUC SCORES FOR ALL MODELS (TEST SET)")
print("=" * 70 + "\n")

summary_data = []
for model_name, data in sorted(roc_data.items(), key=lambda x: x[1]["auc"], reverse=True):
    summary_data.append({
        "Model": model_name,
        "AUC": f'{data["auc"]:.4f}'
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

print("\n" + "=" * 70)


# # SHAP Model

# In[9]:


# ===== RF + SHAP (TEST-only, paper-ready) — All-features & Anthropometric-only =====
# Requirements: shap, scikit-learn, pandas, numpy, matplotlib
# Install if needed:
# !pip install shap scikit-learn pandas numpy matplotlib

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
import shap

# ---------------- Settings ----------------
CSV_PATH      = r"C:\Users\DELL NOAVAR\Desktop\Male.CAD.csv"  # << file path
TARGET        = "CAD"

# 13 anthropometric indices
ANTHRO = ["BMI","BSA","WHR","WHtR","ABSI","CI","BAI","AVI","BRI","BFP","BEE","WHHR","WWI"]

# If True: fit the model with covariates + 13 indices (recommended for the paper)
USE_COVARS    = True
COVARS        = ["Age","Smoking.statuse","Family_history","HDL","LDL",
                 "Salt.use","Meat.without.fat","Fried.food"]

# SHAP on the actual test set only? (recommended: True)
USE_TEST_ONLY = True
TEST_SIZE     = 0.20        # 80/20 split

# Other settings
RANDOM_STATE  = 42
N_TREES       = 600
BG_CAP        = 200         # SHAP background size for speed
TOPK_DEP      = 5           # Number of dependence plots
SAVE_PREFIX   = "men"
OUT_DIR       = "."

# Compatibility of SHAP with NumPy>=2 (needed in some environments)
if not hasattr(np, "bool"):
    np.bool = np.bool_

rng = np.random.default_rng(RANDOM_STATE)
plt.rcParams["figure.dpi"] = 120

# ----- Helper: Convert any SHAP format to 2D [n_samples, n_features] (positive class) -----
def to_2d_shap(a):
    """Robust: list/Explanation/ndarray → 2D array for positive class"""
    if isinstance(a, list):
        a = a[1] if len(a) > 1 else a[0]
    # shap.Explanation
    if hasattr(a, "values"):
        a = a.values
    a = np.asarray(a)
    if a.ndim == 3:      # (n, f, n_classes)
        a = a[:, :, 1 if a.shape[-1] >= 2 else 0]
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a

# ---------------- 1) Read data and prepare ----------------
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()
assert TARGET in df.columns, f"{TARGET} not found! columns={list(df.columns)}"

features_wanted = (COVARS if USE_COVARS else []) + ANTHRO
present = [c for c in features_wanted if c in df.columns]
missing = [c for c in features_wanted if c not in df.columns]
if missing:
    print("⚠️ Missing & dropped:", missing)

X_full = df[present].copy()
y_full = df[TARGET].astype(int)

# Non-numeric → category codes with NaN for missing values
for c in X_full.columns:
    if not np.issubdtype(X_full[c].dtype, np.number):
        X_full[c] = X_full[c].astype("category").cat.codes.replace(-1, np.nan)
X_full = X_full.apply(pd.to_numeric, errors="coerce")

# ---------------- 2) Split + impute without leakage ----------------
if USE_TEST_ONLY:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_full, y_full, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_full
    )
    imp = SimpleImputer(strategy="median").fit(X_tr)
    X_tr_i = pd.DataFrame(imp.transform(X_tr), columns=X_tr.columns, index=X_tr.index)
    X_te_i = pd.DataFrame(imp.transform(X_te), columns=X_te.columns, index=X_te.index)
    X_for_shap_vals = X_te_i.values
else:
    imp = SimpleImputer(strategy="median").fit(X_full)
    X_tr_i = pd.DataFrame(imp.transform(X_full), columns=X_full.columns, index=X_full.index)
    X_te_i = X_tr_i.copy()
    y_tr, y_te = y_full.copy(), y_full.copy()
    X_for_shap_vals = X_tr_i.values  # All data

features_used = list(X_tr_i.columns)
print(f"✅ n_features={len(features_used)} | {features_used}")

# ---------------- 3) Train RF ----------------
rf = RandomForestClassifier(
    n_estimators=N_TREES, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"
).fit(X_tr_i, y_tr)

if USE_TEST_ONLY:
    auc_test = roc_auc_score(y_te, rf.predict_proba(X_te_i)[:,1])
    print(f"RF AUC (TEST) = {auc_test:.3f} | n_train={len(X_tr_i)} | n_test={len(X_te_i)}")

# ---------------- 4) SHAP (TreeExplainer) ----------------
# Background from train for interventional mode (for stability)
BG = X_tr_i.values
if len(BG) > BG_CAP:
    sel = rng.choice(len(BG), BG_CAP, replace=False)
    BG = BG[sel]

# Note: in some versions, model_output="probability" returns a 3D output;
# we convert it to 2D with to_2d_shap.
explainer = shap.TreeExplainer(
    rf, data=BG, model_output="probability", feature_perturbation="interventional"
)
sv = explainer.shap_values(X_for_shap_vals, check_additivity=False)
sv = to_2d_shap(sv)  # ← guaranteed 2D

assert sv.shape[1] == len(features_used), f"SHAP columns mismatch: {sv.shape} vs {len(features_used)}"
shap_df = pd.DataFrame(sv, columns=features_used,
                       index=(X_te_i.index if USE_TEST_ONLY else X_tr_i.index))

# ---------------- 5) Ranking and plots — all features ----------------
mean_abs_all = shap_df.abs().mean(axis=0).sort_values(ascending=False)
rank_all = mean_abs_all.reset_index().rename(columns={"index":"Feature", 0:"mean_abs_shap"})
rank_all.columns = ["Feature","mean_abs_shap"]
print("\n=== SHAP ranking (ALL features) ===")
print(rank_all.to_string(index=False))

outdir = Path(OUT_DIR); outdir.mkdir(parents=True, exist_ok=True)
rank_all.to_csv(outdir / f"{SAVE_PREFIX}_shap_summary_ALL_TESTONLY.csv", index=False)

plt.figure(figsize=(6.2,5.2))
shap.summary_plot(shap_df.values, X_for_shap_vals,
                  feature_names=features_used, plot_type="bar",
                  max_display=len(features_used), show=True)
plt.tight_layout()
plt.savefig(outdir / f"{SAVE_PREFIX}_shap_bar_ALL.png", dpi=200, bbox_inches="tight")

plt.figure(figsize=(7.2,6.2))
shap.summary_plot(shap_df.values, X_for_shap_vals,
                  feature_names=features_used, max_display=len(features_used), show=True)
plt.tight_layout()
plt.savefig(outdir / f"{SAVE_PREFIX}_shap_beeswarm_ALL.png", dpi=200, bbox_inches="tight")

# ---------------- 6) Ranking and plots — only 13 anthropometric indices ----------------
anthro_cols = [c for c in ANTHRO if c in shap_df.columns]
if len(anthro_cols) == 0:
    print("⚠️ None of the 13 indices were found in the data.")
else:
    mean_abs_an = shap_df[anthro_cols].abs().mean(axis=0).sort_values(ascending=False)
    rank_an = mean_abs_an.reset_index().rename(columns={"index":"Feature", 0:"mean_abs_shap"})
    rank_an.columns = ["Feature","mean_abs_shap"]
    rank_an["SHAP_rank"] = rank_an["mean_abs_shap"].rank(ascending=False, method="dense").astype(int)
    print("\n=== SHAP ranking (13 Anthropometric) ===")
    print(rank_an.to_string(index=False))

    rank_an.to_csv(outdir / f"{SAVE_PREFIX}_shap_summary_ANTHRO_TESTONLY.csv", index=False)

    # Bar (anthro)
    plt.figure(figsize=(6.2,5.2))
    plt.barh(rank_an["Feature"][::-1], rank_an["mean_abs_shap"].values[::-1])
    plt.xlabel("Mean |SHAP| (test)")
    plt.title("Anthropometric indices — RF, SHAP (TEST-only)")
    plt.tight_layout()
    plt.savefig(outdir / f"{SAVE_PREFIX}_shap_bar_ANTHRO.png", dpi=200, bbox_inches="tight")
    plt.show()

    # Beeswarm (anthro)
    X_for_bee_an = (X_te_i[anthro_cols].values if USE_TEST_ONLY else X_tr_i[anthro_cols].values)
    plt.figure(figsize=(7.2,6.2))
    shap.summary_plot(shap_df[anthro_cols].values, X_for_bee_an,
                      feature_names=anthro_cols, max_display=len(anthro_cols), show=True)
    plt.tight_layout()
    plt.savefig(outdir / f"{SAVE_PREFIX}_shap_beeswarm_ANTHRO.png", dpi=200, bbox_inches="tight")
    plt.show()

# ---------------- 7) Dependence plots (automatic color selection) ----------------
# Select a color partner using approximate_interactions (lightweight and sufficient for the paper)
base_table = rank_an if len(anthro_cols)>0 else rank_all  # Give priority to anthro
top_feats = base_table.sort_values("mean_abs_shap", ascending=False)["Feature"].tolist()[:TOPK_DEP]

for main in top_feats:
    partners = shap.approximate_interactions(
        main, shap_df.values, X_for_shap_vals, feature_names=features_used
    )
    j = features_used.index(main)
    color_idx = next((p for p in partners if p != j), j)   # First partner other than itself; itself if none
    color_feat = features_used[color_idx]

    print(f"Dependence for {main} | color by: {color_feat}")
    plt.figure()
    shap.dependence_plot(
        main, shap_df.values, X_for_shap_vals,
        feature_names=features_used, interaction_index=color_idx, show=True
    )
    plt.tight_layout()
    plt.savefig(outdir / f"{SAVE_PREFIX}_dep_{main}_color_{color_feat}.png",
                dpi=200, bbox_inches="tight")
    plt.show()

print("\n✅ Saved to:", outdir.resolve())
print("- CSV (ALL):", f"{SAVE_PREFIX}_shap_summary_ALL_TESTONLY.csv")
print("- CSV (ANTHRO):", f"{SAVE_PREFIX}_shap_summary_ANTHRO_TESTONLY.csv")
print("- Figures: *_ALL.png , *_ANTHRO.png , dep_*.png")


# # Comparative Ranking: SHAP ↔ Adjusted Logistic Regression + ΔAUC

# In[4]:


# ===== Comparative Ranking: SHAP ↔ Adjusted Logistic (per-feature) + ΔAUC =====
# Requirements: statsmodels
# !pip install statsmodels

import numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from scipy.stats import spearmanr, kendalltau

# --- Check prerequisites ---
needed = ["shap_df","features_used","X_tr_i","y_tr","X_te_i","y_te","ANTHRO","SAVE_PREFIX","OUT_DIR"]
missing = [v for v in needed if v not in globals()]
assert not missing, f"Run SHAP script first. Missing variables: {missing}"

outdir = Path(OUT_DIR); outdir.mkdir(parents=True, exist_ok=True)

# 1) SHAP rank for 13 indices only
anthro_cols = [c for c in ANTHRO if c in shap_df.columns]
assert len(anthro_cols) > 0, "None of the 13 indices found in shap_df."

shap_rank = (shap_df[anthro_cols].abs().mean(axis=0)
             .sort_values(ascending=False)
             .reset_index().rename(columns={"index":"Feature", 0:"mean_abs_shap"}))
shap_rank["SHAP_rank"] = shap_rank["mean_abs_shap"].rank(ascending=False, method="dense").astype(int)

# 2) Covariates = all model features except 13 indices
covars = [c for c in features_used if c not in anthro_cols]

# Base AUC (covariates only)
Xtr_base = sm.add_constant(X_tr_i[covars], has_constant="add")
Xte_base = sm.add_constant(X_te_i[covars], has_constant="add")
base_model = sm.Logit(y_tr, Xtr_base).fit(disp=False, maxiter=200, method="lbfgs")
auc_base  = roc_auc_score(y_te, base_model.predict(Xte_base))

rows = []
for f in anthro_cols:
    # Standardize 1 SD for this index (on TRAIN)
    zsc = StandardScaler().fit(X_tr_i[[f]])
    Xtr_f = X_tr_i[covars].copy()
    Xte_f = X_te_i[covars].copy()
    Xtr_f[f] = zsc.transform(X_tr_i[[f]])
    Xte_f[f] = zsc.transform(X_te_i[[f]])

    # Design + fit Adjusted Logit (covars + feature f)
    Xtr_design = sm.add_constant(Xtr_f, has_constant="add")
    Xte_design = sm.add_constant(Xte_f, has_constant="add")

    try:
        res = sm.Logit(y_tr, Xtr_design).fit(disp=False, maxiter=400, method="lbfgs")
        beta = float(res.params[f])
        se   = float(res.bse[f])
        pval = float(res.pvalues[f])
        OR   = float(np.exp(beta))
        lo   = float(np.exp(beta - 1.96*se))
        hi   = float(np.exp(beta + 1.96*se))
        zabs = float(abs(beta/se)) if se not in (0, np.nan) else np.nan
        # ΔAUC on TEST
        auc_full = roc_auc_score(y_te, res.predict(Xte_design))
        dAUC     = auc_full - auc_base
        rows.append([f, beta, se, pval, OR, lo, hi, zabs, auc_full, dAUC])
    except PerfectSeparationError:
        # If perfect separation occurs: try GLM Binomial (more stable)
        res = sm.GLM(y_tr, Xtr_design, family=sm.families.Binomial()).fit()
        beta = float(res.params[f]); se = float(res.bse[f]); pval = float(res.pvalues[f])
        OR   = float(np.exp(beta))
        lo   = float(np.exp(beta - 1.96*se)); hi = float(np.exp(beta + 1.96*se))
        zabs = float(abs(beta/se)) if se not in (0, np.nan) else np.nan
        auc_full = roc_auc_score(y_te, res.predict(Xte_design))
        dAUC     = auc_full - auc_base
        rows.append([f, beta, se, pval, OR, lo, hi, zabs, auc_full, dAUC])

logit_df = pd.DataFrame(rows, columns=[
    "Feature","beta_per1SD","SE","p_value","OR_per1SD","CI_low","CI_high","|z|","AUC_full","ΔAUC_test"
])

# Rank logit based on |z| (more stable than raw |beta|)
logit_df["Logit_rank"] = logit_df["|z|"].rank(ascending=False, method="dense").astype(int)

# 3) Merge and comparative ranking
comp = pd.merge(shap_rank, logit_df, on="Feature", how="inner")
comp["Rank_diff"] = comp["Logit_rank"] - comp["SHAP_rank"]
comp = comp.sort_values(["SHAP_rank","Logit_rank"]).reset_index(drop=True)

# Rank correlation
rho_s,  p_s = spearmanr(comp["mean_abs_shap"], comp["|z|"], nan_policy="omit")
tau_k,  p_k = kendalltau(comp["SHAP_rank"], comp["Logit_rank"])

# Save
csv_path  = outdir / f"{SAVE_PREFIX}_Rank_Comparison_SHAP_vsAdjLogit.csv"
xlsx_path = outdir / f"{SAVE_PREFIX}_Rank_Comparison_SHAP_vsAdjLogit.xlsx"
comp.to_csv(csv_path, index=False)
with pd.ExcelWriter(xlsx_path) as xl:
    comp.to_excel(xl, index=False, sheet_name="SHAP_vs_AdjLogit")
    shap_rank.to_excel(xl, index=False, sheet_name="SHAP_only")
    logit_df.to_excel(xl, index=False, sheet_name="AdjLogit_only")

print("✅ Saved:", csv_path.name, "and", xlsx_path.name)
display(comp)

print(f"\nSpearman ρ (mean|SHAP| vs |z|): {rho_s:.3f} (p={p_s:.4g})")
print(f"Kendall τ (rank vs rank):       {tau_k:.3f} (p={p_k:.4g})")
print(f"AUC base (covars-only) = {auc_base:.3f}")


# # Rank-vs-Rank Scatter Plot: SHAP vs Adjusted-Logit

# In[6]:


# ===== Beautiful Rank-vs-Rank (SHAP vs Adjusted-Logit) — square plot + compact in-plot legend =====
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from pathlib import Path

# Read from file if comp is not already in memory
if "comp" not in globals():
    assert "OUT_DIR" in globals() and "SAVE_PREFIX" in globals(), "First create comp or set OUT_DIR/SAVE_PREFIX."
    comp = pd.read_csv(Path(OUT_DIR) / f"{SAVE_PREFIX}_Rank_Comparison_SHAP_vsAdjLogit.csv")

# Appearance and logic settings
FIGSIZE      = (8.2, 8.2)   # Square
POINT_SIZE   = 110
LABEL_OFFSET = (0.12, 0.12)
BOLD_TOPK    = 6
FONT_REG     = 10
FONT_BOLD    = 10.8
LEG_FONTSIZE = 9
OUT_DIR_FIGS = Path(OUT_DIR) if "OUT_DIR" in globals() else Path(".")
PREFIX       = SAVE_PREFIX if "SAVE_PREFIX" in globals() else "out"
OUT_DIR_FIGS.mkdir(parents=True, exist_ok=True)

df = comp.copy().sort_values(["SHAP_rank","Logit_rank"]).reset_index(drop=True)
N = int(max(df[["SHAP_rank","Logit_rank"]].max()))
df["absdiff"] = df["Rank_diff"].abs()
bold_names = set(df.nlargest(BOLD_TOPK, "absdiff")["Feature"])

# Groups
g_logit = df[df["Rank_diff"] < 0]   # Blue ●
g_shap  = df[df["Rank_diff"] > 0]   # Red ×
g_tie   = df[df["Rank_diff"] == 0]  # Gray ■

# Calculate correlations if not already available
try:
    from scipy.stats import spearmanr, kendalltau
    rho, p_r = spearmanr(df["SHAP_rank"], df["Logit_rank"])
    tau, p_t = kendalltau(df["SHAP_rank"], df["Logit_rank"])
    title_txt = f"Men — Rank vs Rank — Spearman ρ={rho:.2f} (p={p_r:.3g}), Kendall τ={tau:.2f} (p={p_t:.3g})"
except Exception:
    title_txt = "Men — Rank vs Rank — SHAP vs Adjusted-Logit"

# ---- Plot ----
fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
ax = plt.gca()

# Plot each group with a distinct marker
h1 = ax.scatter(g_logit["SHAP_rank"], g_logit["Logit_rank"],
                s=POINT_SIZE, c="tab:blue", edgecolors="black", linewidths=0.7, marker="o", alpha=0.95)
h2 = ax.scatter(g_shap["SHAP_rank"],  g_shap["Logit_rank"],
                s=POINT_SIZE*0.95, c="tab:red", edgecolors="black", linewidths=1.2, marker="x", alpha=0.95)
h3 = ax.scatter(g_tie["SHAP_rank"],   g_tie["Logit_rank"],
                s=POINT_SIZE*0.9, c="0.70", edgecolors="black", linewidths=0.7, marker="s", alpha=0.95)

# Diagonal line
ax.plot([0.5, N+0.5], [0.5, N+0.5], ls=(0,(4,4)), color="0.8", lw=1)

# Axes, grid, and styling
ax.set_xlim(0.5, N+0.5); ax.set_ylim(0.5, N+0.5)
ax.invert_xaxis(); ax.invert_yaxis()
ax.set_xticks(range(1, N+1)); ax.set_yticks(range(1, N+1))
ax.grid(which="major", axis="both", color="0.92", lw=0.8)
for spine in ["top","right"]:
    ax.spines[spine].set_visible(False)
ax.set_xlabel("SHAP rank (lower = better)")
ax.set_ylabel("Adjusted-Logit rank (lower = better)")
ax.set_title(title_txt, pad=10)

# Ensure a true square plot (equal aspect ratio)
ax.set_aspect('equal', adjustable='box')

# Labels
texts = []
def add_labels(subdf, color):
    for _, r in subdf.iterrows():
        x, y, name = r["SHAP_rank"], r["Logit_rank"], r["Feature"]
        bold = (name in bold_names)
        tx = ax.text(x + LABEL_OFFSET[0], y + LABEL_OFFSET[1], name,
                     fontsize=(FONT_BOLD if bold else FONT_REG),
                     weight=("bold" if bold else "normal"),
                     color="black",
                     ha="left", va="bottom",
                     path_effects=[pe.withStroke(linewidth=2.8 if bold else 2.2, foreground="white")])
        texts.append(tx)

add_labels(g_logit, "tab:blue")
add_labels(g_shap,  "tab:red")
add_labels(g_tie,   "0.55")

# Label repulsion
try:
    from adjustText import adjust_text
    adjust_text(
        texts, ax=ax,
        arrowprops=dict(arrowstyle="-", lw=0.6, color="0.55", alpha=0.8),
        expand_points=(1.2, 1.4), expand_text=(1.2, 1.4),
        force_points=0.7, force_text=0.7, lim=250
    )
except ImportError:
    pass

# --- Legend: inside at lower center (fully boxed) ---
legend_elems = [
    Line2D([0],[0], marker='o', linestyle='-', color='w',
           label='Better in Logit (Rank_diff < 0)',
           markerfacecolor='tab:blue', markeredgecolor='black', markersize=9),
    Line2D([0],[0], marker='x', linestyle='-', color='tab:red',
           label='Better in SHAP (Rank_diff > 0)',
           markeredgecolor='black', markersize=9, mew=1.2),
    Line2D([0],[0], marker='s', linestyle='-', color='w',
           label='Tie (0)',
           markerfacecolor='0.70', markeredgecolor='black', markersize=9),
]
leg = ax.legend(
    handles=legend_elems,
    loc='lower center',
    bbox_to_anchor=(0.50, 0.05),   # Lower center of the axes
    bbox_transform=ax.transAxes,
    frameon=True, fancybox=False,
    facecolor='white', edgecolor='0.6', framealpha=0.98,
    fontsize=LEG_FONTSIZE,
    borderpad=0.55, labelspacing=0.38,
    handlelength=1.2, handletextpad=0.5,
    markerscale=0.9
)

# Save outputs at high resolution
png_path = OUT_DIR_FIGS / f"{PREFIX}_rank_scatter_SHAP_vs_Logit_clean.png"
pdf_path = OUT_DIR_FIGS / f"{PREFIX}_rank_scatter_SHAP_vs_Logit_clean.pdf"
plt.savefig(png_path, dpi=800, bbox_inches="tight")
plt.savefig(pdf_path, dpi=800, bbox_inches="tight")
plt.show()

