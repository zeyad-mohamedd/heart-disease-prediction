# ❤️ Heart Disease Prediction

Machine learning on the UCI Heart Disease (Cleveland) dataset: predict whether a patient has heart disease from clinical measurements. Models are trained separately for male and female patients, compared with five algorithms, and checked with cross-validation.

## 🗂️ Data

- Source: UCI Machine Learning Repository, Heart Disease dataset, Cleveland subset (`data/processed.cleveland.data`)
- 303 patients, 13 input columns (age, chest pain type, resting blood pressure, cholesterol, max heart rate and others) plus the diagnosis
- The diagnosis (0 to 4) is turned into a binary target: 0 = no disease, 1 = disease
- Cleaning: 6 missing values found, the 6 rows that contain them are dropped; 0 duplicate rows. 297 rows remain, 46.1% with disease

## ⚙️ Method

1. Split the rows by sex (201 male, 96 female) and model each group on its own
2. Stratified 80/20 train and test split inside each group
3. Sex is used only for the split, so each model sees the other 12 features
4. Standard scaling fitted on the training part only (inside a pipeline, so no leakage)
5. Five models: KNN (k=5), Random Forest (100 trees), Logistic Regression, SVM (RBF) and Decision Tree
6. Metrics on the test split: accuracy, precision, recall, F1, plus confusion matrices
7. 5-fold stratified cross-validation on each group for a steadier accuracy estimate

## 📊 Results

All numbers below come from running `src/heart_disease.py` (seed 42). The test split is small, so cross-validation is the more reliable column.

### Male patients (160 train, 41 test)

| Model | Test accuracy | Precision | Recall | F1 | 5-fold CV accuracy |
|---|---|---|---|---|---|
| KNN (k=5) | 0.780 | 0.792 | 0.826 | 0.809 | 0.781 ± 0.065 |
| Random Forest (100 trees) | 0.805 | 0.800 | 0.870 | 0.833 | 0.796 ± 0.080 |
| Logistic Regression | 0.805 | 0.778 | 0.913 | 0.840 | 0.811 ± 0.061 |
| SVM (RBF) | 0.829 | 0.808 | 0.913 | 0.857 | 0.796 ± 0.062 |
| Decision Tree | 0.732 | 0.750 | 0.783 | 0.766 | 0.721 ± 0.044 |

![Male confusion matrices](docs/confusion_male.png)

### Female patients (76 train, 20 test)

| Model | Test accuracy | Precision | Recall | F1 | 5-fold CV accuracy |
|---|---|---|---|---|---|
| KNN (k=5) | 0.800 | 0.667 | 0.400 | 0.500 | 0.864 ± 0.043 |
| Random Forest (100 trees) | 0.800 | 1.000 | 0.200 | 0.333 | 0.895 ± 0.034 |
| Logistic Regression | 0.850 | 1.000 | 0.400 | 0.571 | 0.833 ± 0.052 |
| SVM (RBF) | 0.850 | 1.000 | 0.400 | 0.571 | 0.895 ± 0.034 |
| Decision Tree | 0.650 | 0.250 | 0.200 | 0.222 | 0.823 ± 0.062 |

The female test split has only 20 patients, 5 of them with disease, so its precision, recall and F1 move a lot with a single patient. Read the cross-validation column first.

![Female confusion matrices](docs/confusion_female.png)

### Cross-validated accuracy

![Cross-validated accuracy](docs/cv_accuracy.png)

Full table: `docs/results.csv`. Data cleaning summary: `docs/data_report.json`.

## ▶️ Run

```
pip install -r requirements.txt
python src/heart_disease.py
```

The script prints the cleaning report and the results table, and writes the plots and CSV into `docs/`.

## 🧪 Status

The script was run and every number and image in this README comes from that run. There are no automated tests. This is a learning project, not a medical tool.
