# data_processor.py

import os
import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler
from sklearn.model_selection import StratifiedKFold

class DataProcessor:

    prot_enc_vl = neg_enc_val = 0
    priv_enc_vl = pos_enc_vl = 1

    def __init__(self, config_dataset):

        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        self.cfg = config_dataset
        self.dt_path = os.path.join(
            project_root, 'datasets', self.cfg['name'], f'{self.cfg["name"]}.csv')


    def load_original_data(self):

        self.enc_path = os.path.join(os.path.dirname(self.dt_path),f'encoded_{os.path.basename(self.dt_path)}')
        self.proc_stg_path = os.path.join(os.path.dirname(self.dt_path),
                                          f"{self.cfg['processing_stage']}_{os.path.basename(self.dt_path)}")

        if not os.path.exists(self.proc_stg_path):
            self.ori_data = pd.read_csv(self.dt_path)
            logging.info(f"Dataset loaded successfully from {self.dt_path}")

            if self.cfg['name'] == "bank":
                self.ori_data['day'] = self.ori_data['day'].astype(str)
                self.ori_data['previous_contact'] = self.ori_data['pdays'].apply(lambda x: 0 if x == -1 else 1)
                self.ori_data['pdays'] = self.ori_data['pdays'].apply(lambda x: 0 if x == -1 else x)

            if self.cfg['name'] == 'adult':
                self.ori_data.drop(columns=['educational-num'], inplace=True)

    def encode_data(self):

        if os.path.exists(self.enc_path): logging.info("This dataset is already encoded") ; return

        df = self.ori_data.copy()
        lb_nm = self.cfg['label_name'] ; sens_at = self.cfg['sensitive_attribute']
        neg_lb = self.cfg['negative_label'] ; pos_lb = (set(df[lb_nm].unique()) - {neg_lb}).pop()
        prot_vl = self.cfg['protected_value'] ; priv_vl = (set(df[sens_at].unique()) - {prot_vl})
        if self.cfg['name'] == "bank": priv_vl = next(iter(priv_vl - {'divorced'}))
        else: priv_vl = next(iter((set(df[sens_at].unique()) - {prot_vl})))
        lb_map = {neg_lb: self.neg_enc_val , pos_lb: self.pos_enc_vl}
        sens_map = {prot_vl: self.prot_enc_vl , priv_vl: self.priv_enc_vl}
        if self.cfg['name'] == "bank": sens_map['divorced'] = 0
        df[lb_nm] = df[lb_nm].map(lb_map)
        df[sens_at] = df[sens_at].map(sens_map)

        if not self.cfg['name'] == "compas":
            cat_cols = df.select_dtypes(include=['object']).columns.tolist()
            for col in cat_cols:
                if df[col].nunique() == 2: df[col] = LabelEncoder().fit_transform(df[col])
            one_hot_enc = OneHotEncoder(sparse_output=False, drop='first')
            one_hot_cat_cols = [col for col in cat_cols if df[col].nunique() > 2]
            enc_data = one_hot_enc.fit_transform(df[one_hot_cat_cols])
            enc_col_names = one_hot_enc.get_feature_names_out(one_hot_cat_cols)
            enc_df = pd.DataFrame(enc_data, columns=enc_col_names, index=df.index)
            df = df.drop(columns=one_hot_cat_cols).join(enc_df)
        df.to_csv(self.enc_path, index=False)
        logging.info("Data encoding completed")

    def scale_data(self):

        if self.cfg['name'] == "compas": logging.info("COMPAS shouldn't be scaled") ; return
        if self.cfg['processing_stage'] != "scaled": logging.info("No scalling stage") ; return
        if os.path.exists(self.proc_stg_path): logging.info("This dataset is already encoded and scaled") ; return

        df = pd.read_csv(self.enc_path)
        num_cols = self.ori_data.select_dtypes(include=[np.number]).columns.tolist()
        if self.cfg['name'] == "bank": num_cols.remove('previous_contact')
        df[num_cols] = MinMaxScaler().fit_transform(df[num_cols])

        df.to_csv(self.proc_stg_path, index=False)
        logging.info("Data scaling completed, excluding one-hot encoded columns")

    def split_data(self, num_folds, rd_seed):

        lb_nm = self.cfg['label_name'] ; sens_at = self.cfg['sensitive_attribute']
        bd, st, bn = os.path.dirname(self.dt_path), self.cfg['processing_stage'], os.path.basename(self.dt_path)
        df = pd.read_csv(os.path.join(bd, f"{st}_{bn}"))

        skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=rd_seed)

        self.folds = []
        for train_idx, val_idx in skf.split(df.drop(columns=[lb_nm]), df[lb_nm]):
            X_train, X_test = df.drop(columns=[lb_nm]).iloc[train_idx], df.drop(columns=[lb_nm]).iloc[val_idx]
            y_train, y_test = df[lb_nm].iloc[train_idx], df[lb_nm].iloc[val_idx]
            sens_train, sens_test = df[sens_at].iloc[train_idx], df[sens_at].iloc[val_idx]

            self.folds.append({
                "X_train":X_train,
                "X_test":X_test,
                "y_train":y_train,
                "y_test":y_test,
                "sens_train":sens_train,
                "sens_test":sens_test
                })

        logging.info("Data splitting completed.")

    def train_estimator(self, model_trainer, estim_model, fold):

        estimator = model_trainer.train_model(
            train_data=(self.folds[fold]["X_train"], self.folds[fold]["y_train"]),
            model_name=estim_model, model_id='estimator'
            )

        priv_neg = (self.folds[fold]["sens_train"] == self.priv_enc_vl) & (self.folds[fold]["y_train"] == self.neg_enc_val)
        prot_pos = (self.folds[fold]["sens_train"] == self.prot_enc_vl) & (self.folds[fold]["y_train"] == self.pos_enc_vl)
        self.condition = prot_pos | priv_neg
        indices_to_flip = self.folds[fold]["X_train"].index[self.condition]

        confidences = np.abs(estimator.predict_proba(self.folds[fold]["X_train"])[:, 1][self.condition] - 0.5)
        self.sorted_indices = indices_to_flip[np.argsort(confidences)]

    def introduce_unfairness(self, threshold, method, fold):

        num_to_flip = int(len(self.sorted_indices) * threshold)
        methods = {
            'Random': lambda: np.random.choice(self.sorted_indices, size=num_to_flip, replace=False),
            'Max': lambda: self.sorted_indices[-num_to_flip:],
            'Min': lambda: self.sorted_indices[:num_to_flip]
            }
        indices_flipped = methods[method]()
        self.y_unfair_train = self.folds[fold]["y_train"].copy()
        self.y_unfair_train.loc[indices_flipped] = 1 - self.y_unfair_train.loc[indices_flipped]

        logging.info(f"Introduced unfairness with threshold {threshold} using method {method}.")
        return self.folds[fold]["X_train"], self.y_unfair_train