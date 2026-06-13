# Titanic Survival Prediction - Data Cleaning

This is a Mini Project focused on data preprocessing and cleaning using the classic Titanic dataset. 

## Project Tasks
* Handled missing data (median imputation for Age, mode for Embarked).
* Encoded categorical variables (`Sex` to binary, `Embarked` using One-Hot Encoding).
* Visualized the cleaned Age distribution.
* Exported the processed data for future machine learning modeling.

## Project Structure
* `data/raw/`: Contains the original `titanic.csv` downloaded from Kaggle.
* `data/processed/`: Contains the output `cleaned_titanic.csv`.
* `scripts/`: Contains the Python script to run the cleaning pipeline.
* `notebooks/`: For Jupyter Notebook step-by-step exploration.

## How to Run
1. Ensure you have the required libraries installed: `pip install -r requirements.txt`
2. Place your downloaded `titanic.csv` into the `data/raw/` folder.
3. Run the script from the terminal: `python scripts/clean_titanic.py`