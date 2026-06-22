# visualizer.py

from __future__ import annotations

import gc, logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # must be called before the first pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evaluator import Evaluator

plt.rcParams.update({"font.size": 16})
plt.rcParams.update({
    "xtick.labelsize": 14,  # rótulos do eixo X
    "ytick.labelsize": 14   # rótulos do eixo Y (se quiser também)
})

matplotlib.rcParams["figure.max_open_warning"] = 0  # silence warning

# Aumenta tamanhos de fonte globalmente
matplotlib.rcParams.update({
    "font.size": 18,         # tamanho base
    "axes.titlesize": 20,    # títulos de cada subplot (ax.set_title)
    "axes.labelsize": 18,    # labels de eixos (se você usar set_xlabel/ylabel)
    "xtick.labelsize": 16,   # ticks do eixo X
    "ytick.labelsize": 16,   # ticks do eixo Y
    "legend.fontsize": 16,   # legendas
})

METRICS = [  # 3 performance + 3 fairness → grid 2×3
    "Accuracy",
    "F1 Score",
    "Matthews Correlation Coefficient",
    "Statistical Parity Difference",
    "Equal Opportunity Difference",
    "Equalized Odds Difference",
]
STD_METRICS = [  # 3 performance + 3 fairness → grid 2×3
    "Accuracy_std",
    "F1 Score_std",
    "Matthews Correlation Coefficient_std",
    "Statistical Parity Difference_std",
    "Equal Opportunity Difference_std",
    "Equalized Odds Difference_std",
]
CM_BLOCKS = {  # 3 groups × 4 rates each
    "Full": ["Full_TNR", "Full_FPR", "Full_FNR", "Full_TPR"],
    "Priv": ["Priv_TNR", "Priv_FPR", "Priv_FNR", "Priv_TPR"],
    "Prot": ["Prot_TNR", "Prot_FPR", "Prot_FNR", "Prot_TPR"],
}
THR = "Threshold"  # convenience alias

class Visualizer:  # pylint: disable=too-few-public-methods
    """Small façade around a handful of plotting helpers."""

    def __init__(self, datasets, params, models):
        self.datasets = [d["name"] for d in datasets]
        self.flips = params["flip_method"]
        self.estims = models["estimator_models"]
        self.clfs = models["classification_models"]
        self.xls_path = Path(Evaluator.results_dir, Evaluator.res_medias_filename)
        self.out_root = Path("plots")
        self.out_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _ylim(series: pd.Series):
        lo, hi = series.min(), series.max()
        if np.isclose(lo, hi):
            return lo - 0.1, hi + 0.1
        span = hi - lo
        return lo - 0.1 * span, hi + 0.1 * span

    def run(self) -> None:
        if not self.xls_path.exists(): raise FileNotFoundError(self.xls_path)

        res, csum = pd.read_excel(self.xls_path, sheet_name=None).values()
        logging.info("Loaded evaluation results from %s", self.xls_path)

        res = res.sort_values(by=["Threshold"]).reset_index()
        csum = csum.sort_values(by=["Threshold"]).reset_index()

        self.dict_res_ylims = {}
        self.dict_csum_ylims = {}
        self.dict_res_cm_blocks_ylims = {}
        self.dict_csum_cm_blocks_ylims = {}

        for metric in METRICS:
            res_ylim = pd.concat([
                res[metric] + res[metric + "_std"],
                res[metric] - res[metric + "_std"],
                ], axis=0)
            csum_ylim = pd.concat([
                csum[metric] + csum[metric + "_std"],
                csum[metric] - csum[metric + "_std"],
                ], axis=0)
            self.dict_res_ylims[metric] = self._ylim(res_ylim)
            self.dict_csum_ylims[metric] = self._ylim(csum_ylim)

        for grp, cols in CM_BLOCKS.items():
            self.dict_res_cm_blocks_ylims[grp] = {}
            self.dict_csum_cm_blocks_ylims[grp] = {}
            for col in cols:
                res_cm_ylim = pd.concat([
                    res[col] + res[col + "_std"],
                    res[col] - res[col + "_std"],
                    ], axis=0)
                csum_cm_ylim = pd.concat([
                    csum[col] + csum[col + "_std"],
                    csum[col] - csum[col + "_std"],
                    ], axis=0)
                self.dict_res_cm_blocks_ylims[grp][col] = self._ylim(res_cm_ylim)
                self.dict_csum_cm_blocks_ylims[grp][col] = self._ylim(csum_cm_ylim)

        for ds in self.datasets:
            for est in self.estims:
                self._plot_by_classifier(ds, est, res, csum)
            gc.collect()  # free memory per‑estimator

        for clfs in self.clfs: # Plotar mudando apenas o dataset
            for est in self.estims:
                self._plot_by_dataset(clfs, est, res, csum)
            gc.collect()  # free memory per‑estimator

    def _plot_by_classifier(self, ds, est, res, csum):
        base = self.out_root / ds / f"estimator_{est}"
        for clf in self.clfs:
            # Plot each flip separately + compare flips ---------------------
            acc_list, diff_list = [], []
            for flip in self.flips:
                r_df = self._sel(res, ds, est, clf, flip, inc_baseline=True)
                c_df = self._sel(csum, ds, est, clf, flip)
                if r_df.empty:
                    continue
                acc_list.append(r_df)
                diff_list.append(c_df)
            # Flip comparison (Random × Min × Max) -------------------------
            if acc_list:
                dest = base / f"classificator_{clf}"
                self._plot_all(dest, acc_list, diff_list, est, clf, label_list=self.flips)
        # Classifier comparison per flip ----------------------------------
        for flip in self.flips:
            acc_list, diff_list = [], []
            for clf in self.clfs:
                r_df = self._sel(res, ds, est, clf, flip, inc_baseline=True)
                if r_df.empty:
                    continue
                acc_list.append(r_df)
                diff_list.append(
                    self._sel(csum, ds, est, clf, flip),
                )
            if acc_list:
                dest = base / "compare_models" / flip
                self._plot_all(dest, acc_list, diff_list, est, label_list=self.clfs, flip_override=flip)

    def _plot_by_dataset(self, clfs, est, res, csum):
        base = self.out_root / clfs / f"estimator_{est}"
        for flip in self.flips:
            # Plot each flip separately + compare flips ---------------------
            acc_list, diff_list = [], []
            for ds in self.datasets:
                r_df = self._sel(res, ds, est, clfs, flip, inc_baseline=True)
                c_df = self._sel(csum, ds, est, clfs, flip)
                if r_df.empty:
                    continue
                acc_list.append(r_df)
                diff_list.append(c_df)
            # Flip comparison (Random × Min × Max) -------------------------
            if acc_list:
                dest = base / f"{flip}"
                self._plot_all(dest, acc_list, diff_list, est, clfs, label_list=self.datasets)

    def _sel(self, df, ds, est, clf, flip, *, inc_baseline=False):
        mask = ((df["dataset"] == ds)
              & (df["estimator_model"] == est)
              & (df["classification_model"] == clf)
        )
        if inc_baseline: mask &= df["flip_method"].isin([flip, "no_flip"])
        else:            mask &= df["flip_method"] == flip
        return df.loc[mask].copy()

    def _plot_all(
        self,
        folder: Path,
        acc_df,
        diff_df,
        estim: str,
        classif: str | None = None,
        flip: str | None = None,
        *,
        label_list=None,
        flip_override=None,
    ) -> None:
        folder.mkdir(parents=True, exist_ok=True)

        self._plot_metrics(
            folder / "A - Perf_Fair_Metrics.pdf",
            acc_df,
            "Perf & Fair Metrics",
            estim,
            classif,
            flip or flip_override,
            label_list,
        )
        # self._plot_diff(
        #     folder / "B - Perf_Fair_Diff.pdf",
        #     diff_df,
        #     "Δ & ΣΔ Metrics",
        #     estim,
        #     classif,
        #     flip_override or flip,
        #     label_list,
        # )
        # self._plot_cm(
        #     folder,
        #     acc_df,
        #     estim,
        #     classif,
        #     flip or flip_override,
        #     label_list
        #     )

        # self._plot_cm_diff(
        #     folder,
        #     diff_df,
        #     estim,
        #     classif,
        #     flip or flip_override,
        #     label_list
        #     )

    def _plot_metrics(self, path: Path, data, title, est, clf, flip, labels):
        figs, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        dlist = data if isinstance(data, list) else [data]
        labels = labels or [flip or clf or "data"]
        for ax, metric in zip(axes, METRICS):
            for df_, lbl in zip(dlist, labels):
                ax.errorbar(
                    df_[THR], df_[metric], yerr=df_[metric + "_std"],
                        capsize=5, marker="o", label=lbl,
                            linewidth=6, elinewidth=5)
            xticks = df_[THR].unique()  # ensure only distinct values
            xticks = sorted(xticks)     # optional: sorted order
            xtick_labels = [f"{x:.2f}" for x in xticks]
            ax.set_xticks(xticks)
            ax.set_xticklabels(xtick_labels)
            ax.set_ylabel(metric)
            ax.set_ylim(self.dict_res_ylims[metric])
            ax.grid(True)
        axes[0].legend()
        figs.supxlabel("Pollution Rate $\\rho$")
        figs.tight_layout()
        figs.savefig(path)
        plt.close(figs)

    def _plot_diff(self, path: Path, data, title, est, clf, flip, labels):
        figs, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        dlist = data
        labels = labels or [clf or "data"]
        for ax, metric in zip(axes, METRICS):
            for c_df, lbl in zip(dlist, labels):
                ax.errorbar(c_df[THR], c_df[metric], yerr=c_df[metric + "_std"], marker="o", capsize=5, label=f"ΣΔ {lbl}")
            ax.set_ylabel(metric)
            ax.set_ylim(self.dict_csum_ylims[metric])
            ax.grid(True)
        axes[0].legend()
        figs.supxlabel("Pollution Rate $\\rho$")
        figs.tight_layout()
        figs.savefig(path)
        plt.close(figs)

    def _plot_cm(self, folder: Path, data, est, clf, flip, labels):
        dlist = data if isinstance(data, list) else [data]
        labels = labels or [flip or clf or "data"]
        for grp, cols in CM_BLOCKS.items():
            figs, axes = plt.subplots(2, 2, figsize=(16, 10))
            axes = axes.flatten()
            for ax, col in zip(axes, cols):
                for df_, lbl in zip(dlist, labels):
                    ax.errorbar(df_[THR], df_[col], yerr=df_[col + "_std"], capsize=5, marker="o", label=lbl)
                xticks = df_[THR].unique()  # ensure only distinct values
                xticks = sorted(xticks)     # optional: sorted order
                xtick_labels = [f"{x:.2f}" for x in xticks]
                ax.set_xticks(xticks)
                ax.set_xticklabels(xtick_labels)
                ax.set_ylabel(col)
                ax.set_ylim(self.dict_res_cm_blocks_ylims[grp][col])
                ax.grid(True)
            axes[0].legend()
            figs.supxlabel("Pollution Rate $\\rho$")
            figs.tight_layout()
            figs.savefig(folder / f"Confusion_Matrix_{grp}.pdf", dpi=300)
            plt.close(figs)

    def _plot_cm_diff(self, folder: Path, data, est, clf, flip, labels):
        dlist = data if isinstance(data, list) else [data]
        labels = labels or [flip or clf or "data"]
        for grp, cols in CM_BLOCKS.items():
            figs, axes = plt.subplots(2, 2, figsize=(16, 10))
            axes = axes.flatten()
            for ax, col in zip(axes, cols):
                for df_, lbl in zip(dlist, labels):
                    ax.errorbar(df_[THR], df_[col], yerr=df_[col + "_std"], capsize=5, marker="o", label=lbl)
                ax.set_ylabel(col)
                ax.set_ylim(self.dict_csum_cm_blocks_ylims[grp][col])
                ax.grid(True)
            axes[0].legend()
            figs.supxlabel("Pollution Rate $\\rho$")
            figs.tight_layout()
            figs.savefig(folder / f"Confusion_Matrix_Diff_{grp}.pdf", dpi=300)
            plt.close(figs)