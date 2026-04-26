# Heart Disease Prediction using Patient Health Parameters

This project demonstrates an end-to-end machine learning pipeline for predicting heart disease risk using patient health parameters.

## Project Structure

- `data/heart_disease_data.csv` - sample UCI heart disease dataset in CSV format
- `data/raw/` - sample raw data for multi-dataset training workflows
- `src/data_preprocessing.py` - dataset loading, cleaning, encoding, scaling, split
- `src/model_training.py` - model training, comparison, and saving the best model
- `src/evaluation.py` - evaluation metrics and confusion matrix plotting
- `src/prediction.py` - prediction helper for new patient inputs
- `app.py` - optional Streamlit UI for interactive prediction
- `requirements.txt` - Python dependencies

## Installation

1. Create a virtual environment (recommended):

```bash
python -m venv venv
```

2. Activate your virtual environment:

- Windows PowerShell:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- Windows CMD:
  ```cmd
  .\venv\Scripts\activate.bat
  ```

3. Install requirements:

```bash
pip install -r requirements.txt
```

## Run Training

Train the models and save the best model:

```bash
python src/model_training.py
```

This will load `data/heart_disease_data.csv` and, if necessary, download the raw UCI dataset automatically.

## Train Combined Multi-Dataset Model

Use the extended workflow to merge UCI, Framingham, and cardiovascular datasets, standardize features, and train a combined model:

```bash
python src/multi_dataset_training.py
```

This will create a combined dataset at `data/combined_heart_disease_data.csv`, save the best model to `models/best_multi_dataset_model.joblib`, and write an evaluation report to `models/multi_dataset_evaluation.txt`.

## Run the Streamlit App

Start the app with:

```bash
streamlit run app.py
```

Use the UI to enter patient values and predict heart disease risk.

## Sample Input

- age: 63
- sex: Male
- cp: Typical angina
- trestbps: 145
- chol: 233
- fbs: 1
- restecg: Normal
- thalach: 150
- exang: No
- oldpeak: 2.3
- slope: Downsloping
- ca: 0
- thal: Normal

## Output

The app and prediction module return:
- `prediction`: 0 or 1
- `probability`: risk probability value
- `risk`: `High Risk` or `Low Risk`

## Notes

- The dataset uses UCI Heart Disease features.
- The best performing model is saved to `models/best_heart_disease_model.joblib`.
- The preprocessing pipeline handles missing values, encodes categorical variables, and standardizes numeric features.
