#!/usr/bin/env python
# coding: utf-8

# # Filling in missing qualitative variables

# In[ ]:


import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
import os

# Load data file
file_path = r"C:\Users\DELL NOAVAR\Desktop\CAD1.csv"
data = pd.read_csv(file_path)

# Replace unusual missing values with NaN
data_cleaned = data.replace(["", " ", "?", "-", "NA", "NaN"], np.nan)

# Identify categorical variables (fewer than 3 unique values)
qualitative_vars = [col for col in data_cleaned.columns if data_cleaned[col].nunique() < 3 and data_cleaned[col].dtype != 'float64']

# Convert categorical variables to numeric for KNN processing
data_cleaned[qualitative_vars] = data_cleaned[qualitative_vars].apply(pd.to_numeric, errors='coerce')

# Initialize KNN Imputer
knn_imputer = KNNImputer(n_neighbors=7, weights="uniform", metric="nan_euclidean")

# Fit and transform on the entire dataset to utilize multivariate relationships
data_imputed_array = knn_imputer.fit_transform(data_cleaned)
data_imputed = pd.DataFrame(data_imputed_array, columns=data_cleaned.columns)

# Round qualitative features to the nearest integer (categorical levels)
for col in qualitative_vars:
    data_imputed[col] = np.round(data_imputed[col]).astype(int)

# Check missing values after imputation
missing_after = data_imputed[qualitative_vars].isnull().sum()
print("Missing values after imputation for qualitative variables:\n", missing_after)

# Save output dataset
desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
output_path = os.path.join(desktop_path, "imputed_qualitative_data.csv")
data_imputed.to_csv(output_path, index=False)

print(f"Imputed dataset successfully saved to {output_path}")


# # Filling in missing quantitative variables

# In[ ]:


import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
import os

# Load the data file
file_path = r"C:\Users\DELL NOAVAR\Desktop\imputed_qualitative_data.csv"  # Set your file path
data = pd.read_csv(file_path)

# Replace unusual missing-value indicators with NaN
data_cleaned = data.replace(["", " ", "?", "-", "NA", "NaN"], np.nan)

# Identify quantitative variables (numerical columns)
quantitative_vars = [col for col in data_cleaned.columns if pd.api.types.is_numeric_dtype(data_cleaned[col])]

# Ensure appropriate numeric data types for quantitative variables
data_cleaned[quantitative_vars] = data_cleaned[quantitative_vars].apply(pd.to_numeric, errors='coerce')

# Initialize KNN Imputer
knn_imputer = KNNImputer(n_neighbors=7, weights="uniform", metric="nan_euclidean")

# Apply KNN imputation jointly across all quantitative variables to preserve multivariate relationships
data_cleaned[quantitative_vars] = knn_imputer.fit_transform(data_cleaned[quantitative_vars])

# Check missing values after imputation
missing_quantitative_after = data_cleaned[quantitative_vars].isnull().sum()
print("Missing values after imputation for quantitative variables:\n", missing_quantitative_after)

# Identify the desktop path
desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")

# Set the output file path
output_path = os.path.join(desktop_path, "imputed_quantitative_data.csv")

# Save the imputed dataset
data_cleaned.to_csv(output_path, index=False)
print(f"Imputed dataset saved to {output_path}")

