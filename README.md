# Heart Disease Prediction using Patient Health Parameters

An end-to-end machine learning project for heart disease risk prediction using multi-dataset training. The system focuses on accurate prediction, feature analysis, and model validation to ensure reliable and interpretable results.

---

## Project Structure

- `data/heart_disease_data.csv` - sample UCI heart disease dataset in CSV format  
- `data/raw/` - raw datasets used for multi-dataset training  
- `src/data_preprocessing.py` - data cleaning, encoding, scaling  
- `src/model_training.py` - model training and comparison  
- `src/multi_dataset_training.py` - multi-dataset merging and training  
- `src/evaluation.py` - evaluation metrics and confusion matrix  
- `src/prediction.py` - prediction for new inputs  
- `app.py` - Streamlit UI  
- `requirements.txt` - dependencies  

---

## Installation

```bash
python -m venv venv