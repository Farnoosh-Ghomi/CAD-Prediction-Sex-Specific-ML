# Comparing Machine Learning Models for Coronary Artery Disease Prediction: The Impact of Anthropometric and Sex-Specific Factors

This repository contains the Python scripts and analytical pipelines used in our study on sex-specific coronary artery disease (CAD) risk prediction.

## Repository Contents
- `Fill_CAD12.py`: Preprocessing and multivariate KNN imputation for qualitative and quantitative features.
- `Male_CAD_total.py`: Machine learning pipelines (SVM, RF, DT, KNN, NB, ANN), SHAP analysis, and feature rank comparisons for Men.
- `Female_CAD_total.py`: Corresponding machine learning models, SHAP interpretability, and ranking analysis for Women.

## Requirements
- Python 3.9+
- scikit-learn
- tensorflow / scikeras
- shap
- pandas, numpy, matplotlib, seaborn
