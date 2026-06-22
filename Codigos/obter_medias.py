# obter_medias.py
import pandas as pd
import numpy as np
from statsmodels.formula.api import ols
from pathlib import Path

# Em todas as planilhas
# Eliminar colunas irrelevantes para análise
# Obter a média e desvio padrão de cada métrica

def obter_medias():
    # Load the Excel file
    xls = pd.ExcelFile("results/eval_res.xlsx")

    # Create a dictionary to hold modified sheets
    modified_sheets = {}

    # Iterate through all sheet names
    for sheet_name in xls.sheet_names:

        if sheet_name == 'Differences': continue

        df = xls.parse(sheet_name)

        # Example modification: Add a new column
        df.drop(columns=['experiment_number','processing_stage', 'fold', 'num_trials'], inplace=True)

        df = df.groupby([
            'dataset', 'estimator_model', 'classification_model','flip_method','Threshold'
            ]).agg(['mean', 'std']).reset_index()

        # Flatten MultiIndex columns
        df.columns = ['_'.join(col).strip('_') for col in df.columns.values]

            # Create a custom sort key: 0 for 'no_flip', 1 for others
        df['flip_sort'] = (df['flip_method'] != 'no_flip').astype(int)

        # Sort by classification_model and then by flip_sort
        df = df.sort_values(by=['dataset', 'estimator_model', 'classification_model', 'flip_sort', 'flip_method', 'Threshold'])

        # Drop the helper column
        df = df.drop(columns='flip_sort')

        rename_dict = {
            'Accuracy_mean':'Accuracy',
            'F1 Score_mean':'F1 Score',
            'Matthews Correlation Coefficient_mean':'Matthews Correlation Coefficient',
            'Statistical Parity Difference_mean':'Statistical Parity Difference',
            'Equal Opportunity Difference_mean':'Equal Opportunity Difference',
            'Equalized Odds Difference_mean':'Equalized Odds Difference',
            'Full_TNR_mean':'Full_TNR',
            'Full_FPR_mean':'Full_FPR',
            'Full_FNR_mean':'Full_FNR',
            'Full_TPR_mean':'Full_TPR',
            'Priv_TNR_mean':'Priv_TNR',
            'Priv_FPR_mean':'Priv_FPR',
            'Priv_FNR_mean':'Priv_FNR',
            'Priv_TPR_mean':'Priv_TPR',
            'Prot_TNR_mean':'Prot_TNR',
            'Prot_FPR_mean':'Prot_FPR',
            'Prot_FNR_mean':'Prot_FNR',
            'Prot_TPR_mean':'Prot_TPR',
        }

        # Rename columns
        df = df.rename(columns=rename_dict)

        modified_sheets[sheet_name] = df

    # Write all modified sheets to a new file
    with pd.ExcelWriter("results/resultados.xlsx", engine='openpyxl') as writer:
        for sheet_name, df in modified_sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)


def linear_regression():

    # ---------- CONFIG (adjust if your column names differ) ----------
    PATH_IN  = Path("results/eval_res.xlsx")   # uploaded file
    SHEET    = 0                              # 0 = first sheet
    PATH_OUT = Path("results/regressao_linear.xlsx")

    COL_DATASET      = "dataset"
    COL_MODEL        = "classification_model"        # or 'classifier'
    COL_FLIP         = "flip_method"
    COL_THRESHOLD    = "Threshold"
    COL_METRIC_START = "Accuracy"     # first metric column name
    # -----------------------------------------------------------------

    # 1) Load data
    df = pd.read_excel(PATH_IN, sheet_name=SHEET)

    def safe(col: str) -> str:
        return (
            col.strip()
               .replace(" ", "_")
               .replace("%", "pct")
               .replace("-", "_")
               .replace("(", "_")
               .replace(")", "")
        )

    df.rename(columns=safe, inplace=True)

    df[COL_THRESHOLD] = df[COL_THRESHOLD].astype(float)  # make sure

    # 2) Identify metric columns automatically (all after 'accuracy')
    start = df.columns.get_loc(COL_METRIC_START)
    metric_cols = df.columns[start:start+6]

    # 3) Ensure every Min/Max/Random group has its own 0.00 point
    #    -> include *no_flip* rows alongside the chosen flip_method.
    usable_flips = ["Min", "Max", "Random"]              # groups we’ll report
    base_rows    = df[df[COL_FLIP] == "no_flip"]

    results = []

    for (dset, model, flip) in (
            df[df[COL_FLIP].isin(usable_flips)]
            [[COL_DATASET, COL_MODEL, COL_FLIP]]
            .drop_duplicates()
            .itertuples(index=False)
        ):

        sub = pd.concat([
            df[(df[COL_DATASET] == dset) &
            (df[COL_MODEL]   == model) &
            (df[COL_FLIP]    == flip)],
            # copy the common 0‑threshold rows and relabel their flip_method
            base_rows[(base_rows[COL_DATASET] == dset) &
                    (base_rows[COL_MODEL]   == model)]
            .assign(**{COL_FLIP: flip})
        ], ignore_index=True)

        # sanity check: should now have 25 obs = 5 folds × 5 thresholds
        if len(sub) != 25:
            print(f"⚠️  Unexpected count for {dset}-{model}-{flip}: {len(sub)} obs")
            continue

        for metric in metric_cols:
            model_fit = ols(f"{metric} ~ {COL_THRESHOLD}", data=sub).fit()

            slope  = model_fit.params[COL_THRESHOLD]
            intercept = model_fit.params["Intercept"]

            se     = model_fit.bse[COL_THRESHOLD]
            pval   = model_fit.pvalues[COL_THRESHOLD]
            ci_low, ci_high = model_fit.conf_int().loc[COL_THRESHOLD]

            r2     = model_fit.rsquared
            rmse   = np.sqrt(model_fit.mse_resid)
            f_stat = model_fit.fvalue
            f_pval = model_fit.f_pvalue
            n_obs  = int(model_fit.nobs)

            results.append({
                "dataset"      : dset,
                "model"        : model,
                "flip_method"  : flip,
                "metric"       : metric,
                "slope"        : slope,
                "intercept"    : intercept,
                "std_err"      : se,
                "p_value"      : pval,
                "ci_95_lower"  : ci_low,
                "ci_95_upper"  : ci_high,
                "r_squared"    : r2,
                "rmse"         : rmse,
                "F_stat"       : f_stat,
                "F_p_value"    : f_pval,
                "n_obs"        : n_obs,
            })

    # 4) Save everything to Excel (one sheet per metric, or all together)
    out = pd.DataFrame(results)
    out.to_excel(PATH_OUT, index=False)

    print(f"✅ Done! {len(out)} regressions written to {PATH_OUT}")


if __name__ == "__main__":
    obter_medias()
    linear_regression()