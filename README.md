# Mushroom Edibility Classification Using Physical Properties

## Project Overview
An end-to-end supervised machine learning project comparing Decision Tree classifiers using Gini impurity and entropy to classify mushrooms as edible or poisonous/unknown based on physical and environmental characteristics.

## Dataset
The notebook uses `secondary_data.csv`, whose dimensions and attributes match the [UCI Secondary Mushroom dataset](https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset). The dataset contains simulated observations, rather than independent field measurements.

| Dataset characteristic | Value |
|---|---:|
| Original records | 61,069 |
| Duplicate records removed | 146 |
| Records after cleaning | 60,923 |
| Original missing values | 307,463 |
| Input features | 20 |
| Edible records | 27,181 |
| Poisonous / unknown records | 33,742 |
| Test records | 12,185 |

## Machine Learning Workflow
1. Data inspection, duplicate removal and replacement of missing categorical values with `Unknown`.
2. Exploratory data analysis using Matplotlib, Seaborn and Plotly.
3. Target label encoding and one-hot encoding of categorical predictors.
4. An 80:20 train–test split with `random_state=42`.
5. Training of Decision Tree classifiers using Gini impurity and entropy.
6. Evaluation using accuracy, precision, recall, F1-score, confusion matrices, ROC-AUC and five-fold cross-validation.
7. Hyperparameter search using GridSearchCV and RandomizedSearchCV.

## Model Performance

Recorded baseline results from the notebook:

| Model | Training accuracy | Test accuracy | Test errors |
|---|---:|---:|---:|
| Decision Tree (Gini) | 100.00% | 99.95% | 6 |
| Decision Tree (Entropy) | 100.00% | 99.92% | 10 |

The Gini model correctly classified 12,179 of 12,185 test records. The results describe performance on a held-out subset of this simulated dataset, not performance on real-world mushrooms.

## Key Insights
- Cap colour, cap surface and interactions between categorical features show differences in class proportions.
- Numerical measurements overlap between classes, supporting the use of categorical predictors alongside physical dimensions.
- The Gini model made four errors in which poisonous/unknown records were classified as edible. High overall accuracy does not establish safety.

## Technologies
Python, NumPy, Pandas, Matplotlib, Seaborn, Plotly, Scikit-learn and Jupyter Notebook.

## How to Run
1. Download the Secondary Mushroom dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset).
2. Extract the corresponding semicolon-separated secondary dataset and save it as `secondary_data.csv` beside the notebook.
3. Install the dependencies and launch Jupyter:
   ```bash
   pip install -r requirements.txt
   jupyter notebook
   ```
4. Open `mushroom_edibility_classification.ipynb` and run the cells in order.

## Reproducibility Notes
The supplied notebook is retained unchanged, including its original outputs. Before relying on the tuning comparison, change `best_random_model = grid_search.best_estimator_` to `best_random_model = random_search.best_estimator_` and rerun the affected cells. The existing train–test split does not specify `stratify=y`, despite the conclusion describing stratified sampling. The stored shape output also conflicts with the current CSV parsing code and later outputs; rerun to refresh it.

Future improvements include preprocessing within a scikit-learn pipeline for cross-validation, using group-aware validation if species identifiers are available, and investigating false-edible predictions.

## Disclaimer
This project is for educational and research purposes only. It must not be used to identify mushrooms for consumption or to make food-safety decisions.
