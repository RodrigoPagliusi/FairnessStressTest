# model_trainer.py

import os, json, logging, joblib, optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import optuna.visualization as vis
from sklearn.model_selection import train_test_split
from sklearn.metrics import matthews_corrcoef
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

optuna.logging.set_verbosity(optuna.logging.ERROR)

class ModelTrainer:

    SIZE_THRESHOLD = 20 * 1024 ** 2  # 20 MB

    MODEL_MAP = {
        "RandomForest": RandomForestClassifier,
        "MLPClassifier": MLPClassifier,
        "DecisionTree": DecisionTreeClassifier,
        "LogisticRegression": LogisticRegression,
        "SVC": SVC
    }

    script_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(script_dir, 'config_hyperparam.json')) as f:
        hyperparameters = json.load(f)

    def __init__(self, experiment_number, num_trials, val_test_size, dataset_name, estimator, fold, hyper_paralel, num_jobs):
        self.experiment_number = experiment_number
        self.num_trials = num_trials
        self.val_test_size = val_test_size
        self.hyper_paralel = hyper_paralel
        self.num_jobs = num_jobs
        self.dataset_name = dataset_name
        self.fold = fold
        self.model_dir = os.path.join("models", str(experiment_number), dataset_name, estimator, f"Fold_{str(fold + 1)}")
        os.makedirs(self.model_dir, exist_ok=True)

    def train_model(self, train_data, model_name, model_id, flip='no', threshold=''):
        filename = os.path.join(self.model_dir, f"{model_name}_{model_id}{flip}{threshold}.joblib")
        if os.path.isfile(filename):
            logging.info(f"Loaded existing {model_id} model from {filename}")
            return joblib.load(filename)

        logging.info(f"Training {model_name} {model_id} model with {threshold}"
                     f" {flip} flips\n{self.dataset_name} - Fold {self.fold + 1}"
                     f" - Experiment {str(self.experiment_number)}")

        X_train, y_train = train_data
        X_val_train, X_val_test, y_val_train, y_val_test = train_test_split(
            X_train, y_train, test_size=self.val_test_size, stratify=y_train
            )

        def objective(trial):
            params = self._sample_params(trial, model_name)

            if model_name == "LogisticRegression":
                if params["penalty"] != "elasticnet":
                    params.pop("l1_ratio", None)
            if model_name == "RandomForest": params["n_jobs"] = 1

            model = self.MODEL_MAP[model_name](**params)
            model.fit(X_val_train, y_val_train)
            y_val_pred = model.predict(X_val_test)
            score = matthews_corrcoef(y_val_test, y_val_pred)
            return score

        study = optuna.create_study(
            direction='maximize',
            study_name=f"{model_name}_{model_id}{flip}{threshold}",
            sampler=TPESampler(),
            pruner=MedianPruner(n_startup_trials = 5)
            )
        study.optimize(objective, n_trials=self.num_trials, n_jobs=1)

        logging.info(f"Best hyperparameters for {model_name} {model_id}"
                     f" model with {threshold} {flip} flips\n{self.dataset_name}"
                     f" - Fold {self.fold + 1}: \n{study.best_params}")

        best_params = study.best_params.copy()

        if model_name == "MLPClassifier":
            hls = best_params.get("hidden_layer_sizes")
            if isinstance(hls, int):
                id2shape = {0: (50,), 1: (100,), 2: (100, 50)}
                best_params["hidden_layer_sizes"] = id2shape[hls]
            best_params.setdefault("max_iter", 1000)

        if model_name == "LogisticRegression":
            if best_params.get("penalty") != "elasticnet":
                best_params.pop("l1_ratio", None)

        best_model = self.MODEL_MAP[model_name](**best_params)
        best_model.fit(X_train, y_train)

        tmp = filename + ".tmp"
        joblib.dump(best_model, tmp, compress=False)

        if os.path.getsize(tmp) > self.SIZE_THRESHOLD:
            joblib.dump(best_model, filename, compress=("lzma", 3))
        else:
            joblib.dump(best_model, filename, compress=("zlib", 3))

        os.remove(tmp)

        joblib.load(filename)

        logging.info("Model saved to %s (%.2f MB)", filename, os.path.getsize(filename) / 2**20)
        return best_model

    def _sample_params(self, trial, model_name):
        params = {}
        for param_name, param_opts in self.hyperparameters[model_name].items():
            if param_opts['type'] == 'int':
                params[param_name] = trial.suggest_int(
                    param_name, param_opts['low'], param_opts['high'], step=param_opts.get('step', 1))
            elif param_opts['type'] == 'float':
                params[param_name] = trial.suggest_float(
                    param_name, param_opts['low'], param_opts['high'], log=param_opts.get('log', False))
            elif param_opts['type'] == 'categorical':
                choices = param_opts['choices']
                if param_name == "hidden_layer_sizes":
                    id2shape = {0: (50,), 1: (100,), 2: (100, 50)}
                    code = trial.suggest_categorical(param_name, choices)  # code: 0/1/2
                    shape = id2shape[code]
                    params[param_name] = shape
                else:
                    params[param_name] = trial.suggest_categorical(param_name, choices)

        if model_name == "MLPClassifier":
            params.setdefault("max_iter", 1000)

        return params