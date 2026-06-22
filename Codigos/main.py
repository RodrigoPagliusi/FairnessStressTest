# main.py

import argparse, json, logging, sys, os, io, psutil, itertools
from obter_medias import obter_medias
from data_processor import DataProcessor
from model_trainer import ModelTrainer
from evaluator import Evaluator
from visualizer import Visualizer
from concurrent.futures import ProcessPoolExecutor

process = psutil.Process(os.getpid())
process.nice(psutil.HIGH_PRIORITY_CLASS)

script_dir = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Fairness in Machine Learning Models Tests")
parser.add_argument('--generate_plots', action='store_true', help='Generate plots from existing results')
args = parser.parse_args()

with open(os.path.join(script_dir, "config_params.json"), 'r') as config_file: config_params = json.load(config_file)
with open(os.path.join(script_dir, "config_datasets.json"), 'r') as config_file: config_datasets = json.load(config_file)
with open(os.path.join(script_dir, "config_models.json"), 'r') as config_file: config_models = json.load(config_file)

class _Tee(io.TextIOBase):
    """Helper: mirror writes to console AND logger."""
    def __init__(self, stream, level=logging.INFO):
        self._stream = stream
        self._level = level
    def write(self, msg):
        self._stream.write(msg)
        if msg.strip():
            for line in msg.rstrip().splitlines():
                logging.log(self._level, line)
    def flush(self):
        self._stream.flush()

def setup_logging(log_level, log_file):
    """Set up root logger, warnings capture, and full stdout/stderr tee."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    log_dir = os.path.dirname(log_file)
    if log_dir: os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="a", encoding="utf-8"),
            logging.StreamHandler(sys.__stdout__)  # use true original stdout
        ],
        force=True   # overwrites any prior config, requires Python 3.8+
    )

    logging.captureWarnings(True)
    sys.stdout = _Tee(sys.__stdout__, logging.INFO)
    sys.stderr = _Tee(sys.__stderr__, logging.ERROR)

def prepare_datasets(
    config_datasets=config_datasets,
    ):
    for config_dataset in config_datasets:
        data_processor = DataProcessor(config_dataset)
        data_processor.load_original_data()
        data_processor.encode_data()
        data_processor.scale_data()

def generate_plots(
    config_params=config_params,
    config_datasets=config_datasets,
    config_models=config_models,
):
    visualizer = Visualizer(config_datasets, config_params, config_models)
    visualizer.run()
    logging.info("Plots generated")

def main_experiments(
    config_params=config_params,
    config_datasets=config_datasets,
    config_models=config_models,
    experiment_number=0,
    rd_seed=None
    ):

    setup_logging(config_params['logging']['log_level'],
                  config_params['logging']['log_file'])

    logging.info("Program started")

    hyper_paralel = config_params['num_trials'] >= 6

    data_processors_list = []
    for config_dataset in config_datasets:
        data_processor = DataProcessor(config_dataset)
        data_processor.split_data(config_params["num_folds"], rd_seed)
        data_processors_list.append(data_processor)

    for config_dataset, data_processor in zip(config_datasets, data_processors_list):
        for fold in range(config_params["num_folds"]):
            for estimator in config_models["estimator_models"]:
                model_trainer = ModelTrainer(
                    experiment_number,
                    config_params["num_trials"],
                    config_params["val_test_size"],
                    config_dataset["name"],
                    estimator, fold, hyper_paralel, config_params['number_of_jobs'])
                data_processor.train_estimator(model_trainer, estimator, fold)

                for classifier in config_models["classification_models"]:
                    evaluator = Evaluator(experiment_number,config_dataset['name'],config_dataset['processing_stage'],
                                        fold, estimator,classifier,config_params['num_trials'])
                    original_classificator = model_trainer.train_model(
                        train_data=(data_processor.folds[fold]["X_train"], data_processor.folds[fold]["y_train"]),
                        model_name=classifier, model_id='classifier')
                    evaluator.evaluate_model(model=original_classificator,
                        X_test=data_processor.folds[fold]["X_test"], y_test=data_processor.folds[fold]["y_test"],
                        sens_test=data_processor.folds[fold]["sens_test"])

                    combinations = list(itertools.product(config_params['flip_method'], config_params['thresholds']))

                    for method_flip, threshold in combinations:
                        unfair_train_data = data_processor.introduce_unfairness(
                            threshold, method=method_flip, fold=fold)

                        classification_model = model_trainer.train_model(
                            train_data=unfair_train_data,
                            model_name=classifier, model_id='classifier',
                            flip=f'_{method_flip}', threshold=f'_{str(threshold)}')

                        evaluator.evaluate_model(
                            model=classification_model,
                            X_test=data_processor.folds[fold]["X_test"],
                            y_test=data_processor.folds[fold]["y_test"],
                            sens_test=data_processor.folds[fold]["sens_test"],
                            flip_method=method_flip,
                            threshold=threshold)

def run_experiment(i):
    main_experiments(experiment_number=i, rd_seed=i)

if __name__ == '__main__':

    # prepare_datasets(
    #     config_datasets=config_datasets,
    #     )

    # with ProcessPoolExecutor(max_workers=config_params['number_of_exp_jobs']) as executor:
    #     list(executor.map(run_experiment, range(1, config_params['number_of_experiments'] + 1)))

    # obter_medias()
    generate_plots()