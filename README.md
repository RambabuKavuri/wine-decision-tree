# Sheet 5 – Wine Decision Tree Classification and Regression Metrics

## Project title
Decision Tree Model Selection on the Wine Dataset

## Data provenance and dependencies
- Classification: built-in `sklearn.datasets.load_wine` (178 rows, 13 numeric features, 3 classes); no external download.
- Regression: six self-created numeric input/target pairs in the source code.
- Python 3.9+, scikit-learn and NumPy. Install with `python -m pip install -r requirements.txt`.

## Structure
- `decision_tree_experiment.py`: independent Sheet 5 task.
- `walkthrough/reproduce_walkthrough.py`: separate walkthrough reproduction folder.
- `tests/test_experiment.py`: boundary and behavior tests.
- `outputs/`: actual experiment, walkthrough and test output.

## Walkthrough note
The exact Sheet 3 Hands-On Code Walkthrough code and inputs were not attached in this conversation. The walkthrough folder therefore contains a clearly labeled, self-contained illustrative toy example. Replace its arrays with the exact Sheet 3 sample inputs if they differ.

## Run
```bash
python -m pip install -r requirements.txt
python decision_tree_experiment.py
python walkthrough/reproduce_walkthrough.py
python -m unittest discover -s tests -v
```

## Split, pipeline and tuning settings
A stratified 60/20/20 split (train/development/test), random seed 42, is used. Training-fold comparison uses 5-fold StratifiedKFold macro-F1 for depths 1, 3 and 5. A depth-1 tree and an unrestricted tree are compared on train and development scores. GridSearchCV tunes `max_depth` [1, 3, 5, None] and `min_samples_leaf` [1, 2, 4] using 3 stratified folds drawn only from development data. The selected model is refit on train + development, then evaluated once on the held-out test set.

## Why test data is not used for tuning
Repeatedly selecting settings based on test results leaks test-set information into model selection and makes the reported score optimistically biased. The test set must remain unseen until the final evaluation.

## Output and observations
The program records the candidate-fold scores, train/development comparison, grid results, selected settings, labeled confusion matrix, macro F1, per-class precision/recall/F1, one misclassification explanation when an error occurs, and separate regression MAE/RMSE/R². See `outputs/experiment_output.txt`.

## Limitations
A single split and small grid may not represent all possible performance. The toy walkthrough may not match Sheet 3's exact supplied sample because those inputs were not provided here. Regression data is illustrative only.
