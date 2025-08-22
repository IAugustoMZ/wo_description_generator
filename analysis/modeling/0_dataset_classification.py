import os
import re
import mlflow
import optuna
import logging
import argparse
import warnings
import numpy as np
import pandas as pd
import mlflow.sklearn
from joblib import dump
from sklearn.svm import SVC
from nltk.corpus import stopwords
from xgboost import XGBClassifier
from collections import defaultdict
from sklearn.pipeline import Pipeline
from scipy.sparse import hstack, csr_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score



# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ignore warnings
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(description="Dataset classification model training")
parser.add_argument("--n-opt", type=int, default=50, help="Number of Optuna trials per model")
args = parser.parse_args()
N_OPT = args.n_opt


def preprocess_text_series(series):
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    patterns = [
        r'\b\w{3}-\w{3}-\w{4}\b',
        r'\b\w{10}\b',
        r'\b\w{3}-\w{4}\b',
        r'\b\w{6}\b',
        r'\b\w{3}-\w{2}-\w{5}\b',
        r'\b\d{10}\b',
        r'\b\d+\b',
        r'\b\w*\d\w*\b',
        r'\balert\d+\b',
        r'\bbkisbm[\w\d_]+\b',
        r'\b\w+sdv\w+\b',
        r'\bkv\w+\b'
    ]
    def process_text(text):
        tokens = str(text).split()
        tokens = [word for word in tokens if word.lower() not in stop_words]
        for pattern in patterns:
            tokens = [word for word in tokens if not re.match(pattern, word)]
        tokens = [re.sub(r'[^\w\s]', '', word) for word in tokens]
        tokens = [stemmer.stem(word) for word in tokens]
        tokens = [lemmatizer.lemmatize(word) for word in tokens]
        return ' '.join(tokens)
    return series.astype(str).apply(process_text)

# Paths
DATA_DIR = "/app/analysis/data/processed/modeling/datasets_classif"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "validation.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
FEATURES_PATH = '/app/analysis/data/processed/feature_store'

# Load data
def load_data(path):
    df = pd.read_csv(path)
    # Use the processed column if available, otherwise preprocess
    if 'long_description_processed' in df.columns:
        X = df[['long_description_processed', 'equipment_code']]
    else:
        raise ValueError("No suitable text column found in input CSV.")
    y = df[['dataset']]

    # Transform 'dataset' column: 'top' -> 1, 'bottom' -> 0
    y = y['dataset'].map({'top': 1, 'bottom': 0}).to_frame()
    
    return X, y

x_train, y_train = load_data(TRAIN_PATH)
x_val, y_val = load_data(VAL_PATH)
x_test, y_test = load_data(TEST_PATH)

# load mutual information terms csv
mi_terms = pd.read_csv(os.path.join(FEATURES_PATH, "mutual_information_terms.csv"))

# Define model names outside of MLflow run
model_names = [
    "logreg", "ridge", "lasso", "elasticnet", "rf", "gb", "xgb", "svc", "dt", "knn", "nb"
]
studies = {}
best_trials = {}

def prepare_features(x_train, x_val, x_test, mi_terms, k_MI):
    # ... (same as before)
    logger.info(f"Selecting top {k_MI} mutual information terms...")
    top_mi_terms = mi_terms.sort_values("mutual_information", ascending=False).head(k_MI)["term"].tolist()
    logger.info(f"Top MI terms: {top_mi_terms[:5]}{'...' if len(top_mi_terms) > 5 else ''}")

    def add_term_features(df, terms, text_col):
        logger.info(f"Adding MI term binary features to DataFrame with shape {df.shape}...")
        for term in terms:
            col_name = f"{term}_is_present"
            df[col_name] = df[text_col].str.contains(rf"\b{re.escape(term)}\b", case=False, na=False).astype(int)
        logger.info(f"Added {len(terms)} MI term features.")
        return df

    x_train_ = add_term_features(x_train.copy(), top_mi_terms, "long_description_processed")
    x_val_ = add_term_features(x_val.copy(), top_mi_terms, "long_description_processed")
    x_test_ = add_term_features(x_test.copy(), top_mi_terms, "long_description_processed")

    logger.info("Extracting TF-IDF features...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(x_train_["long_description_processed"])
    X_val_tfidf = tfidf.transform(x_val_["long_description_processed"])
    X_test_tfidf = tfidf.transform(x_test_["long_description_processed"])
    logger.info(f"TF-IDF feature shapes: train={X_train_tfidf.shape}, val={X_val_tfidf.shape}, test={X_test_tfidf.shape}")

    logger.info("One-hot encoding equipment_code column...")
    ohe = OneHotEncoder(handle_unknown="ignore")
    X_train_ohe = ohe.fit_transform(x_train_[["equipment_code"]])
    X_val_ohe = ohe.transform(x_val_[["equipment_code"]])
    X_test_ohe = ohe.transform(x_test_[["equipment_code"]])
    logger.info(f"One-hot encoded shapes: train={X_train_ohe.shape}, val={X_val_ohe.shape}, test={X_test_ohe.shape}")

    logger.info("Extracting MI binary features...")
    mi_train = x_train_[[col for col in x_train_.columns if col.endswith("_is_present")]].values
    mi_val = x_val_[[col for col in x_val_.columns if col.endswith("_is_present")]].values
    mi_test = x_test_[[col for col in x_test_.columns if col.endswith("_is_present")]].values

    logger.info("Stacking all features into sparse matrices...")
    X_train_features = hstack([X_train_tfidf, csr_matrix(X_train_ohe), csr_matrix(mi_train)])
    X_val_features = hstack([X_val_tfidf, csr_matrix(X_val_ohe), csr_matrix(mi_val)])
    X_test_features = hstack([X_test_tfidf, csr_matrix(X_test_ohe), csr_matrix(mi_test)])

    logger.info(f"Final feature shapes: train={X_train_features.shape}, val={X_val_features.shape}, test={X_test_features.shape}")
    return X_train_features, X_val_features, X_test_features

def get_model(trial, model_name):
    k_best = trial.suggest_int("k_best", 10, 500)
    if model_name == "logreg":
        estimator = LogisticRegression(penalty=None, max_iter=1000, class_weight="balanced", random_state=42, solver='saga')
    elif model_name == "ridge":
        c = trial.suggest_loguniform("ridge_C", 1e-3, 10)
        estimator = LogisticRegression(penalty='l2', max_iter=1000, class_weight="balanced", random_state=42, solver='saga', C=c)
    elif model_name == "lasso":
        c = trial.suggest_loguniform("lasso_C", 1e-3, 10)
        estimator = LogisticRegression(penalty='l1', max_iter=1000, class_weight="balanced", random_state=42, solver='saga', C=c)
    elif model_name == "elasticnet":
        c = trial.suggest_loguniform("en_C", 1e-3, 10)
        l1_ratio = trial.suggest_uniform("en_l1_ratio", 0, 1)
        estimator = LogisticRegression(penalty='elasticnet', max_iter=1000, class_weight="balanced", random_state=42, solver='saga', C=c, l1_ratio=l1_ratio)
    elif model_name == "rf":
        n_estimators = trial.suggest_int("rf_n_estimators", 50, 200)
        max_depth = trial.suggest_int("rf_max_depth", 3, 20)
        estimator = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, class_weight="balanced", random_state=42)
    elif model_name == "gb":
        n_estimators = trial.suggest_int("gb_n_estimators", 50, 200)
        lr = trial.suggest_loguniform("gb_lr", 1e-3, 0.5)
        max_depth = trial.suggest_int("gb_max_depth", 3, 20)
        estimator = GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=lr, random_state=42, max_depth=max_depth)
    elif model_name == "xgb":
        n_estimators = trial.suggest_int("xgb_n_estimators", 50, 200)
        lr = trial.suggest_loguniform("xgb_lr", 1e-3, 0.5)
        estimator = XGBClassifier(n_estimators=n_estimators, learning_rate=lr, use_label_encoder=False, eval_metric="mlogloss", scale_pos_weight=1, random_state=42)
    elif model_name == "svc":
        c = trial.suggest_loguniform("svc_C", 1e-3, 10)
        kernel = trial.suggest_categorical("svc_kernel", ["linear", "rbf", "poly", "sigmoid"])
        if kernel == "rbf" or kernel == "sigmoid":
            gamma = trial.suggest_loguniform("svc_gamma", 1e-4, 10)
            estimator = SVC(C=c, kernel=kernel, gamma=gamma, class_weight="balanced", probability=True, random_state=42)
        elif kernel == "poly":
            gamma = trial.suggest_loguniform("svc_gamma", 1e-4, 10)
            degree = trial.suggest_int("svc_degree", 2, 5)
            estimator = SVC(C=c, kernel=kernel, gamma=gamma, degree=degree, class_weight="balanced", probability=True, random_state=42)
        else:  # linear
            estimator = SVC(C=c, kernel=kernel, class_weight="balanced", probability=True, random_state=42)
    elif model_name == "dt":
        max_depth = trial.suggest_int("dt_max_depth", 3, 20)
        criterion = trial.suggest_categorical("dt_criterion", ["gini", "entropy", "log_loss"])
        estimator = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, class_weight="balanced", random_state=42)
    elif model_name == "knn":
        n_neighbors = trial.suggest_int("knn_n_neighbors", 3, 15)
        metric = trial.suggest_categorical("knn_metric", ["euclidean", "manhattan", "chebyshev", "minkowski"])
        estimator = KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric)
    elif model_name == "nb":
        estimator = MultinomialNB()
    else:
        raise ValueError("Unknown model")

    pipeline = Pipeline([
        ("select_k_best", SelectKBest(mutual_info_classif, k=k_best)),
        ("scaler", RobustScaler(with_centering=False)),  # with_centering=False for sparse input
        ("clf", estimator)
    ])
    return pipeline

for model_name in model_names:
    with mlflow.start_run(run_name=f"dataset_classification_{model_name}"):
        def objective(trial):
            k_MI = trial.suggest_int("k_MI", 1, 5000)
            logger.info(f"Preparing features for model {model_name} with k_MI={k_MI}")
            X_train_features_, X_val_features_, _ = prepare_features(
                x_train, x_val, x_test, mi_terms, k_MI
            )
            y_val_array = np.array(y_val).ravel()
            skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
            metrics = defaultdict(list)
            for fold, (_, val_idx) in enumerate(skf.split(X_val_features_, y_val_array)):
                logger.info(f"Training fold {fold+1}/10 for model: {model_name}")
                model = get_model(trial, model_name)
                model.fit(X_train_features_, y_train)
                X_fold_val = X_val_features_[val_idx]
                y_fold_val = y_val_array[val_idx]
                y_pred = model.predict(X_fold_val)
                metrics["accuracy"].append(accuracy_score(y_fold_val, y_pred))
                metrics["f1"].append(f1_score(y_fold_val, y_pred, average="weighted"))
                metrics["precision"].append(
                    precision_score(y_fold_val, y_pred, average="weighted", zero_division=0)
                )
                metrics["recall"].append(
                    recall_score(y_fold_val, y_pred, average="weighted", zero_division=0)
                )
                try:
                    if hasattr(model, "predict_proba"):
                        if len(np.unique(y_fold_val)) == 2:
                            y_proba = model.predict_proba(X_fold_val)[:, 1]
                            metrics["roc_auc"].append(
                                roc_auc_score(y_fold_val, y_proba)
                            )
                        else:
                            y_proba = model.predict_proba(X_fold_val)
                            metrics["roc_auc"].append(
                                roc_auc_score(y_fold_val, y_proba, multi_class="ovr", average="weighted")
                            )
                    else:
                        metrics["roc_auc"].append(np.nan)
                except Exception:
                    metrics["roc_auc"].append(np.nan)
            avg_f1 = np.mean(metrics["f1"])
            std_f1 = np.std(metrics["f1"])
            avg_precision = np.mean(metrics["precision"])
            avg_recall = np.mean(metrics["recall"])
            avg_roc_auc = np.nanmean(metrics["roc_auc"])
            trial_number = trial.number
            # Log metrics
            mlflow.log_metric(f"{model_name}_val_f1_mean_trial_{trial_number}", avg_f1)
            mlflow.log_metric(f"{model_name}_val_f1_std_trial_{trial_number}", std_f1)
            mlflow.log_metric(f"{model_name}_val_acc_mean_trial_{trial_number}", np.mean(metrics["accuracy"]))
            mlflow.log_metric(f"{model_name}_val_acc_std_trial_{trial_number}", np.std(metrics["accuracy"]))
            mlflow.log_metric(f"{model_name}_val_precision_mean_trial_{trial_number}", avg_precision)
            mlflow.log_metric(f"{model_name}_val_recall_mean_trial_{trial_number}", avg_recall)
            mlflow.log_metric(f"{model_name}_val_roc_auc_mean_trial_{trial_number}", avg_roc_auc)

            # Log parameters
            for param_name, param_value in trial.params.items():
                mlflow.log_param(f"{model_name}_trial_{trial_number}_{param_name}", param_value)
            logger.info(f"Model: {model_name}, Trial: {trial_number}, k_MI: {k_MI}, mean F1: {avg_f1:.4f}, std F1: {std_f1:.4f}, params: {trial.params}")
            return avg_f1

        logger.info(f"Running Optuna optimization for model: {model_name}")
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_OPT)
        studies[model_name] = study
        best_trials[model_name] = study.best_trial
        logger.info(f"Best trial for {model_name}: F1={study.best_trial.value:.4f}, params={study.best_trial.params}")

# Select the best model across all studies
best_model_name = max(best_trials, key=lambda k: best_trials[k].value)
best_trial = best_trials[best_model_name]
logger.info(f"Best model selected: {best_model_name} with F1={best_trial.value:.4f}")

# Use the best k_MI from the best trial for the best model
k_MI = best_trial.params["k_MI"]
logger.info(f"Preparing final features with k_MI={k_MI} for best model: {best_model_name}")
X_train_features, X_val_features, X_test_features = prepare_features(x_train, x_val, x_test, mi_terms, k_MI)
y_train = y_train.values.ravel()
y_val = y_val.values.ravel()
y_test = y_test.values.ravel()

def get_best_model(trial):
    return get_model(trial, best_model_name)
best_model = get_best_model(best_trial)
logger.info(f"Fitting best model: {best_model_name}")
best_model.fit(X_train_features, y_train)

# Evaluate on validation and test
logger.info("Evaluating best model on validation set...")
y_val_pred = best_model.predict(X_val_features)
logger.info("Evaluating best model on test set...")
y_test_pred = best_model.predict(X_test_features)

# Validation metrics
val_acc = accuracy_score(y_val, y_val_pred)
val_f1 = f1_score(y_val, y_val_pred, average="weighted")
val_precision = precision_score(y_val, y_val_pred, average="weighted", zero_division=0)
val_recall = recall_score(y_val, y_val_pred, average="weighted", zero_division=0)
try:
    if len(np.unique(y_val)) == 2:
        val_roc_auc = roc_auc_score(y_val, best_model.predict_proba(X_val_features)[:, 1])
    else:
        val_roc_auc = roc_auc_score(y_val, best_model.predict_proba(X_val_features), multi_class="ovr", average="weighted")
except Exception:
    val_roc_auc = np.nan

# Test metrics
test_acc = accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred, average="weighted")
test_precision = precision_score(y_test, y_test_pred, average="weighted", zero_division=0)
test_recall = recall_score(y_test, y_test_pred, average="weighted", zero_division=0)
try:
    if len(np.unique(y_test)) == 2:
        test_roc_auc = roc_auc_score(y_test, best_model.predict_proba(X_test_features)[:, 1])
    else:
        test_roc_auc = roc_auc_score(y_test, best_model.predict_proba(X_test_features), multi_class="ovr", average="weighted")
except Exception:
    test_roc_auc = np.nan

# Log metrics
with mlflow.start_run(run_name=f"final_{best_model_name}"):
    logger.info("Logging final metrics to MLflow...")
    mlflow.log_metric("final_val_accuracy", val_acc)
    mlflow.log_metric("final_val_f1", val_f1)
    mlflow.log_metric("final_val_precision", val_precision)
    mlflow.log_metric("final_val_recall", val_recall)
    mlflow.log_metric("final_val_roc_auc", val_roc_auc)
    mlflow.log_metric("final_test_accuracy", test_acc)
    mlflow.log_metric("final_test_f1", test_f1)
    mlflow.log_metric("final_test_precision", test_precision)
    mlflow.log_metric("final_test_recall", test_recall)
    mlflow.log_metric("final_test_roc_auc", test_roc_auc)

    logger.info("Validation Results:")
    print("Validation Results:")
    print(classification_report(y_val, y_val_pred))
    logger.info("Test Results:")
    print("Test Results:")
    print(classification_report(y_test, y_test_pred))

    logger.info("Logging best model to MLflow and saving to disk...")
    mlflow.sklearn.log_model(best_model, "model")
    dump(best_model, "/app/analysis/modeling/dataset_classifier.joblib")
    logger.info("All done.")
