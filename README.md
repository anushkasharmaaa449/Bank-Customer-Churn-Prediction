# Bank Customer Churn Prediction

A machine learning project that predicts which bank customers are likely to leave, with a simple website built using Flask.

## Dataset
`Churn_Modelling.csv` has 10,000 customers and 14 columns. About 20.4% of the customers left the bank. The target column is `Exited` (1 = left, 0 = stayed).

## Steps
1. Loaded and checked the data
2. Pre-processing: removed ID columns, encoded text columns, split into training and test sets, and scaled values
3. Visualised the data with graphs
4. Trained Logistic Regression and Random Forest models
5. Compared the models and checked feature importance

## Results
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.714 | 0.387 | 0.700 | 0.499 | 0.777 |
| Random Forest | 0.825 | 0.554 | 0.703 | 0.620 | 0.861 |

Random Forest performed best. The most important features were age, number of products and account balance.

## Project files
- `churn_prediction.ipynb`: analysis and model training
- `app.py`: Flask web application
- `templates/index.html`: web page
- `requirements.txt`: required libraries

## How to run
1. Install the libraries: `python -m pip install -r requirements.txt`
2. Open `churn_prediction.ipynb` and click **Run All**.
3. Start the website: `python app.py`
4. Open http://127.0.0.1:5000 in your browser.