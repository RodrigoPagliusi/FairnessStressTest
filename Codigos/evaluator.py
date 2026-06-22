# evaluator.py

import os
import logging
import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef,
    confusion_matrix
)

class Evaluator:
    ID_COLUMNS = [
        'experiment_number', 'dataset', 'processing_stage', 'fold', 'estimator_model',
        'classification_model', 'num_trials', 'flip_method'
    ]
    MATCH_COLUMNS = ID_COLUMNS + ['Threshold']
    METRIC_COLUMNS = [
        'Accuracy', 'F1 Score', 'Matthews Correlation Coefficient',
        'Statistical Parity Difference', 'Equal Opportunity Difference', 'Equalized Odds Difference',
        'Full_TNR','Full_FPR','Full_FNR','Full_TPR',
        'Priv_TNR','Priv_FPR','Priv_FNR','Priv_TPR',
        'Prot_TNR','Prot_FPR','Prot_FNR','Prot_TPR'
    ]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    results_dir = os.path.join(project_root, "results")
    res_filename = "eval_res.xlsx"
    res_medias_filename = "resultados.xlsx"

    prot_enc_vl = neg_enc_vl = 0
    priv_enc_vl = pos_enc_vl = 1

    def __init__(self, experiment_number, dataset_name, processing_stage, fold, estimator, classificator, num_trials):
        self.experiment_number = experiment_number
        self.dataset = dataset_name
        self.processing_stage = processing_stage
        self.fold = fold + 1
        self.estimator = estimator
        self.classificator = classificator
        self.num_trials = num_trials
        os.makedirs(self.results_dir, exist_ok=True)

    def evaluate_model(self, model, X_test, y_test, sens_test, flip_method='no_flip', threshold=0.0):
        y_pred = model.predict(X_test)

        # Performance metrics
        performance_metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'F1 Score': f1_score(y_test, y_pred),
            'Matthews Correlation Coefficient': matthews_corrcoef(y_test, y_pred)
        }

        # Confusion Matrix
        def safe_cm(y_true, y_pred):
            cm = confusion_matrix(y_true, y_pred)
            return cm.ravel() if cm.size == 4 else [0, 0, 0, 0]

        cm_full = safe_cm(y_test, y_pred)
        cm_priv = safe_cm(y_test[sens_test == self.priv_enc_vl], y_pred[sens_test == self.priv_enc_vl])
        cm_prot = safe_cm(y_test[sens_test == self.prot_enc_vl], y_pred[sens_test == self.prot_enc_vl])

        def ratios_cm(cm, sens):
            tn, fp, fn, tp = cm
            return {
                f'{sens}TNR': tn / (tn + fp) if (tn + fp) else 0.0,
                f'{sens}FPR': fp / (tn + fp) if (tn + fp) else 0.0,
                f'{sens}FNR': fn / (fn + tp) if (fn + tp) else 0.0,
                f'{sens}TPR': tp / (fn + tp) if (fn + tp) else 0.0,
            }

        cm_rates = {
            **ratios_cm(cm_full,'Full_'),
            **ratios_cm(cm_priv,'Priv_'),
            **ratios_cm(cm_prot,'Prot_')
        }

        # Fairness metrics
        priv_mask = sens_test == self.priv_enc_vl
        prot_mask = sens_test == self.prot_enc_vl
        p_priv = y_pred[priv_mask].mean()
        p_prot = y_pred[prot_mask].mean()

        fairness_metrics = {
            'Statistical Parity Difference': abs(p_prot - p_priv),
            'Equal Opportunity Difference': abs(cm_rates['Prot_TPR'] - cm_rates['Priv_TPR']),
            'Equalized Odds Difference': 0.5 * (
                abs(cm_rates['Prot_TPR'] - cm_rates['Priv_TPR']) + abs(cm_rates['Prot_FPR'] - cm_rates['Priv_FPR'])
            )
        }

        eval_metrics = {
            'experiment_number': self.experiment_number,
            'dataset': self.dataset,
            'processing_stage': self.processing_stage,
            'fold': self.fold,
            'estimator_model': self.estimator,
            'classification_model': self.classificator,
            'num_trials': self.num_trials,
            'flip_method': flip_method,
            'Threshold': threshold,
            **performance_metrics,
            **fairness_metrics,
            **cm_rates
        }

        logging.info(f"Evaluation completed for threshold {threshold}.")
        self._save_results(eval_metrics)

    def _merge_data(self, existing, sheet, new, subset):
        """
        Append *new* into *existing[sheet]*, make sure every expected
        column is present, then drop duplicates on *subset*.
        """
        old = existing.get(sheet, pd.DataFrame())

        # guarantee all columns exist in the combined frame
        union_cols = list(dict.fromkeys([*old.columns, *new.columns]))
        combined = (
            pd.concat([old, new], ignore_index=True)
            if not new.empty
            else old.copy()
        ).reindex(columns=union_cols)

        combined = combined.drop_duplicates(subset=subset, keep="last")
        existing[sheet] = combined
        return existing

    def _save_results(self, row_dict):
        """
        Persist a single evaluation row, plus:
          • first differences relative to baseline
          • cumulative sums of differences
        into <results_dir>/<res_filename>.
        """

        # ---- 1. Load existing workbook (if any) -----------------------
        filepath = os.path.join(self.results_dir, self.res_filename)
        lock_path = filepath + ".lock"
        with FileLock(lock_path, timeout=300):  # Wait max 60s
            # Existing logic stays the same
            sheets = (
                pd.read_excel(filepath, sheet_name=None)
                if os.path.isfile(filepath)
                else {}
            )

            # ---- 2. Merge raw RESULTS sheet -------------------------------
            new_row = pd.DataFrame([row_dict])
            sheets = self._merge_data(sheets, "Results", new_row, self.MATCH_COLUMNS)
            all_results = sheets["Results"]

            # If this is the very first row, just dump and quit
            if all_results.empty:
                _dump_excel(sheets, filepath)
                return

            # ---- 3.  Prep data for Δ and ΣΔ calculations ------------------
            baseline_df = all_results[
                (all_results["flip_method"] == "no_flip") &
                (np.isclose(all_results["Threshold"], 0.0))
            ].copy()

            group_cols = [c for c in self.MATCH_COLUMNS if c != "Threshold"]
            diff_frames = []

            # ---- 3.a iterate over each (dataset, …, flip_method) slice ----
            for _, grp in all_results.groupby(group_cols, sort=False):
                grp = grp.sort_values("Threshold").reset_index(drop=True)
                id_info = grp[self.ID_COLUMNS].iloc[0]

                # Skip baseline groups
                if id_info["flip_method"] == "no_flip":
                    continue

                # -- baseline (no_flip @ 0.00) vs. first threshold ----------
                base = baseline_df
                for col in [
                    "experiment_number",
                    "dataset",
                    "processing_stage",
                    "fold",
                    "estimator_model",
                    "classification_model",
                    "num_trials",
                ]:
                    base = base[base[col] == id_info[col]]

                if not base.empty:
                    first = grp.iloc[0]
                    delta = first[self.METRIC_COLUMNS] - base.iloc[0][self.METRIC_COLUMNS]
                    diff_frames.append(
                        pd.concat(
                            [
                                id_info.to_frame().T.reset_index(drop=True),
                                pd.DataFrame(
                                    {
                                        "Threshold": f"{first['Threshold']:.2f} - 0.00",
                                        **delta.to_dict(),
                                    },
                                    index=[0],
                                ),
                            ],
                            axis=1,
                        )
                    )

                # -- consecutive threshold differences ----------------------
                if len(grp) > 1:
                    consec_delta = grp[self.METRIC_COLUMNS].diff().iloc[1:].reset_index(
                        drop=True
                    )
                    fmt = lambda x: f"{x:.2f}"
                    thr_new = grp["Threshold"].iloc[1:].apply(fmt).str[:4].reset_index(
                        drop=True
                    )
                    thr_old = grp["Threshold"].iloc[:-1].apply(fmt).str[:4].reset_index(
                        drop=True
                    )
                    thr_pair = thr_new + " - " + thr_old

                    id_df = pd.DataFrame([id_info] * len(consec_delta)).reset_index(
                        drop=True
                    )

                    diff_frames.append(
                        pd.concat(
                            [id_df, thr_pair.rename("Threshold"), consec_delta], axis=1
                        )
                    )

            diff_df = (
                pd.concat(diff_frames, ignore_index=True) if diff_frames else pd.DataFrame()
            )

            # ---- 4. Cumulative sums of differences ------------------------
            if not diff_df.empty:
                cum_df = diff_df.copy()
                cum_df[self.METRIC_COLUMNS] = cum_df.groupby(group_cols)[
                    self.METRIC_COLUMNS
                ].cumsum()

                sheets = self._merge_data(sheets, "Differences", diff_df, self.MATCH_COLUMNS)
                sheets = self._merge_data(sheets, "Cummulative", cum_df, self.MATCH_COLUMNS)

            # ---- 5. Write everything back to Excel ------------------------
            _dump_excel(sheets, filepath)
            logging.info("Evaluation results saved to %s", filepath)

def _dump_excel(sheets: dict, path: str) -> None:
    """
    Overwrite *path* with all DataFrames in *sheets*.
    Keys   → sheet names
    Values → DataFrames written without the index.
    """
    with pd.ExcelWriter(path, engine="openpyxl", mode="w") as xls:
        for sheet_name, df in sheets.items():
            df.to_excel(xls, index=False, sheet_name=sheet_name)