# Heart Disease Dataset Information

## Overview

This project uses the famous **Heart Disease Dataset** from the UCI Machine Learning Repository. The dataset is used to predict the presence of heart disease in patients based on various medical attributes.

## Dataset Details

- **Source**: UCI Machine Learning Repository / Kaggle
- **Size**: 303 instances
- **Features**: 13 input features + 1 target variable
- **Target**: Binary classification (0 = No disease, 1 = Disease)
- **Missing Values**: None (in the cleaned version)

## Download Links

1. **UCI Repository**: https://archive.ics.uci.edu/ml/datasets/heart+disease
2. **Kaggle**: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

## Feature Descriptions

### 1. Age
- **Type**: Numerical (Integer)
- **Range**: 29-77 years (typically)
- **Description**: Age of the patient in years
- **Importance**: High - Older age increases heart disease risk

### 2. Sex
- **Type**: Categorical (Binary)
- **Values**: 
  - 0 = Female
  - 1 = Male
- **Description**: Gender of the patient
- **Importance**: High - Males have higher risk

### 3. CP (Chest Pain Type)
- **Type**: Categorical (Multi-class)
- **Values**:
  - 0 = Typical angina
  - 1 = Atypical angina
  - 2 = Non-anginal pain
  - 3 = Asymptomatic
- **Description**: Type of chest pain experienced
- **Importance**: Very High - Key diagnostic indicator

### 4. Trestbps (Resting Blood Pressure)
- **Type**: Numerical (Integer)
- **Range**: 94-200 mm Hg (typically)
- **Description**: Resting blood pressure on admission to hospital
- **Normal Range**: 120/80 mm Hg
- **Importance**: Medium - High BP indicates risk

### 5. Chol (Serum Cholesterol)
- **Type**: Numerical (Integer)
- **Range**: 126-564 mg/dl (typically)
- **Description**: Serum cholesterol level
- **Normal Range**: < 200 mg/dl
- **Importance**: Medium - High cholesterol is a risk factor

### 6. FBS (Fasting Blood Sugar)
- **Type**: Categorical (Binary)
- **Values**:
  - 0 = FBS ≤ 120 mg/dl
  - 1 = FBS > 120 mg/dl
- **Description**: Whether fasting blood sugar is greater than 120 mg/dl
- **Importance**: Low-Medium - Diabetes indicator

### 7. Restecg (Resting Electrocardiographic Results)
- **Type**: Categorical (Multi-class)
- **Values**:
  - 0 = Normal
  - 1 = Having ST-T wave abnormality
  - 2 = Showing probable or definite left ventricular hypertrophy
- **Description**: Resting electrocardiographic results
- **Importance**: Medium

### 8. Thalach (Maximum Heart Rate Achieved)
- **Type**: Numerical (Integer)
- **Range**: 71-202 bpm (typically)
- **Description**: Maximum heart rate achieved during exercise test
- **Normal Range**: 220 - age
- **Importance**: High - Lower max HR indicates risk

### 9. Exang (Exercise Induced Angina)
- **Type**: Categorical (Binary)
- **Values**:
  - 0 = No
  - 1 = Yes
- **Description**: Whether exercise induced angina
- **Importance**: High - Important diagnostic sign

### 10. Oldpeak
- **Type**: Numerical (Float)
- **Range**: 0-6.2 (typically)
- **Description**: ST depression induced by exercise relative to rest
- **Importance**: High - ECG indicator of ischemia

### 11. Slope (Slope of Peak Exercise ST Segment)
- **Type**: Categorical (Multi-class)
- **Values**:
  - 0 = Upsloping
  - 1 = Flat
  - 2 = Downsloping
- **Description**: The slope of the peak exercise ST segment
- **Importance**: High - Diagnostic indicator

### 12. CA (Number of Major Vessels)
- **Type**: Categorical (Multi-class)
- **Values**: 0, 1, 2, 3
- **Description**: Number of major vessels colored by fluoroscopy
- **Importance**: Very High - Direct measure of blockage

### 13. Thal (Thalassemia)
- **Type**: Categorical (Multi-class)
- **Values**:
  - 0 = Normal
  - 1 = Fixed defect
  - 2 = Reversible defect
  - 3 = Unknown/Not described
- **Description**: Blood disorder indicator
- **Importance**: Medium-High

## Target Variable

### Target
- **Type**: Binary
- **Values**:
  - 0 = No heart disease (< 50% diameter narrowing)
  - 1 = Heart disease present (> 50% diameter narrowing)
- **Description**: Diagnosis of heart disease
- **Distribution**: Relatively balanced (~54% disease, ~46% no disease)

## Dataset Statistics

### Class Distribution
- **No Disease (0)**: ~165 samples (54%)
- **Disease (1)**: ~138 samples (46%)
- **Balance**: Good balance, no major class imbalance

### Feature Statistics

| Feature   | Mean   | Std Dev | Min  | Max  |
|-----------|--------|---------|------|------|
| age       | 54.4   | 9.0     | 29   | 77   |
| trestbps  | 131.6  | 17.5    | 94   | 200  |
| chol      | 246.3  | 51.8    | 126  | 564  |
| thalach   | 149.6  | 22.9    | 71   | 202  |
| oldpeak   | 1.04   | 1.16    | 0    | 6.2  |

## Data Quality

### Strengths
✅ No missing values in the cleaned version  
✅ Well-documented features  
✅ Balanced target classes  
✅ Clinically relevant features  
✅ Standardized measurements  
✅ Sufficient sample size for training  

### Considerations
⚠️ Limited sample size (303 instances)  
⚠️ May not represent all populations  
⚠️ Some features have outliers  
⚠️ Temporal data not included  

## Feature Importance Ranking

Based on typical analysis:

1. **CA** (Number of major vessels) - Highest
2. **CP** (Chest pain type) - Very High
3. **Thalach** (Max heart rate) - High
4. **Oldpeak** (ST depression) - High
5. **Exang** (Exercise induced angina) - High
6. **Slope** (ST segment slope) - Medium-High
7. **Thal** (Thalassemia) - Medium-High
8. **Age** - Medium
9. **Sex** - Medium
10. **Trestbps** (Resting BP) - Low-Medium
11. **Chol** (Cholesterol) - Low-Medium
12. **Restecg** (Resting ECG) - Low
13. **FBS** (Fasting blood sugar) - Low

## Correlations with Target

Strong positive correlations (higher values → more likely to have disease):
- CP (Chest pain type = 2,3)
- Oldpeak
- CA
- Exang

Strong negative correlations (higher values → less likely to have disease):
- Thalach (Maximum heart rate)
- Slope

## Data Preprocessing Requirements

### For this dataset:
1. ✅ **Missing Values**: None to handle
2. ✅ **Categorical Encoding**: Already numerically encoded
3. ✅ **Feature Scaling**: Required (StandardScaler recommended)
4. ✅ **Outlier Treatment**: Optional (some features have outliers)
5. ✅ **Train-Test Split**: 80-20 or 70-30 recommended

## Usage in This Project

### Preprocessing Pipeline
1. Load data from CSV
2. Check for missing values (imputation if needed)
3. Encode categorical variables (already done)
4. Scale numerical features (StandardScaler)
5. Split into train/test sets (80/20)

### Model Training
- Multiple algorithms trained and compared
- Hyperparameter tuning via GridSearchCV
- 5-fold cross-validation for robust evaluation

### Expected Performance
- **Accuracy**: 80-90%
- **ROC-AUC**: 0.85-0.95
- **F1-Score**: 0.80-0.90

## Citations

If using this dataset in research or publications:

```
Dua, D. and Graff, C. (2019). UCI Machine Learning Repository 
[http://archive.ics.uci.edu/ml]. Irvine, CA: University of California, 
School of Information and Computer Science.
```

**Original Contributors:**
1. Hungarian Institute of Cardiology. Budapest
2. University Hospital, Zurich, Switzerland
3. University Hospital, Basel, Switzerland
4. V.A. Medical Center, Long Beach and Cleveland Clinic Foundation

## Additional Resources

- **Medical Context**: https://www.heart.org/
- **Feature Explanations**: https://www.mayoclinic.org/
- **Dataset Analysis**: Check `notebooks/EDA.ipynb`

## Ethical Considerations

⚠️ **Important Disclaimers:**

1. This is a **research/educational dataset**
2. Models trained on this data are **not for clinical use**
3. Always consult **qualified medical professionals** for diagnosis
4. Results should not be used for **medical decision-making**
5. Dataset may not represent **all populations equally**

## Questions?

For questions about the dataset:
- Check the UCI repository documentation
- Review the EDA notebook in this project
- Contact the project maintainer

---

**Last Updated**: 2024  
**Version**: 1.0
