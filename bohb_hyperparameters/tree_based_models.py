# ==============================================================
# Advanced BOHB Optimization:
# - Non-linear Budget Scaling
# - Adaptive Learning Rate
# - 15-Fold Stratified CV
# - ROC-AUC Scoring
# ==============================================================

import os
import socket
import numpy as np
import pandas as pd
import warnings
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import hpbandster.core.nameserver as hpns
from hpbandster.optimizers import BOHB
from hpbandster.core.worker import Worker
import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH
import serpent

warnings.filterwarnings("ignore")
np.random.seed(42)

# ======== PATCH serpent for numpy serialization ========
def serialize_numpy_bool(serializer, obj, out, level):
    serializer._serialize(bool(obj), out, level)
serpent.Serializer.dispatch[np.bool_] = serialize_numpy_bool

def serialize_numpy_str(serializer, obj, out, level):
    serializer._serialize(str(obj), out, level)
serpent.Serializer.dispatch[np.str_] = serialize_numpy_str

def serialize_numpy_int(serializer, obj, out, level):
    serializer._serialize(int(obj), out, level)
serpent.Serializer.dispatch[np.int64] = serialize_numpy_int
serpent.Serializer.dispatch[np.int32] = serialize_numpy_int

def serialize_numpy_float(serializer, obj, out, level):
    serializer._serialize(float(obj), out, level)
serpent.Serializer.dispatch[np.float64] = serialize_numpy_float
serpent.Serializer.dispatch[np.float32] = serialize_numpy_float


# ======== LOAD DATA ========
df = pd.read_csv("/Users/admin/Desktop/preprocessed.csv")
X = df.drop("Landslide", axis=1)
y = df["Landslide"]

# Optional scaling for boosting models
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ======== DEFINE CONFIGSPACE ========
def get_configspace(model_name):
    cs = CS.ConfigurationSpace()
    if model_name == "RandomForest":
        cs.add_hyperparameters([
            CSH.UniformIntegerHyperparameter("n_estimators", 200, 1000),
            CSH.UniformIntegerHyperparameter("max_depth", 2, 40),
            CSH.UniformIntegerHyperparameter("min_samples_split", 2, 15),
            CSH.UniformIntegerHyperparameter("min_samples_leaf", 1, 10),
            CSH.CategoricalHyperparameter("max_features", ["sqrt", "log2", "None"]),
            CSH.CategoricalHyperparameter("bootstrap", [True, False]),
        ])
    elif model_name == "XGBoost":
        cs.add_hyperparameters([
            CSH.Constant("n_estimators", 700),  # fixed
            CSH.UniformIntegerHyperparameter("max_depth", 2, 12),
            CSH.UniformFloatHyperparameter("learning_rate", 0.01, 0.3, log=True),
            CSH.UniformFloatHyperparameter("subsample", 0.5, 1.0),
            CSH.UniformFloatHyperparameter("colsample_bytree", 0.5, 1.0),
            CSH.UniformFloatHyperparameter("gamma", 0.0, 5.0),
            CSH.UniformFloatHyperparameter("reg_alpha", 0.0, 5.0),
            CSH.UniformFloatHyperparameter("reg_lambda", 0.0, 5.0),
        ])
    elif model_name == "LightGBM":
        cs.add_hyperparameters([
            CSH.Constant("n_estimators", 700),  # fixed
            CSH.UniformIntegerHyperparameter("max_depth", -1, 30),
            CSH.UniformFloatHyperparameter("learning_rate", 0.01, 0.3, log=True),
            CSH.UniformIntegerHyperparameter("num_leaves", 31, 256),
            CSH.UniformFloatHyperparameter("feature_fraction", 0.5, 1.0),
            CSH.UniformFloatHyperparameter("bagging_fraction", 0.5, 1.0),
            CSH.UniformIntegerHyperparameter("bagging_freq", 0, 10),
            CSH.UniformIntegerHyperparameter("min_child_samples", 10, 100),
            CSH.UniformFloatHyperparameter("reg_alpha", 0.0, 5.0),
            CSH.UniformFloatHyperparameter("reg_lambda", 0.0, 5.0),
        ])
    elif model_name == "CatBoost":
        cs.add_hyperparameters([
            CSH.Constant("iterations", 700),  # fixed
            CSH.UniformIntegerHyperparameter("depth", 3, 12),
            CSH.UniformFloatHyperparameter("learning_rate", 0.01, 0.3, log=True),
            CSH.UniformFloatHyperparameter("l2_leaf_reg", 1.0, 10.0),
            CSH.UniformFloatHyperparameter("bagging_temperature", 0.0, 5.0),
            CSH.UniformIntegerHyperparameter("border_count", 32, 255),
        ])
    return cs


# ======== WORKER DEFINITION ========
class ModelWorker(Worker):
    def __init__(self, model_name, X, y, min_budget, max_budget, **kwargs):
        super().__init__(**kwargs)
        self.model_name = model_name
        self.X = X
        self.y = y
        self.min_budget = min_budget
        self.max_budget = max_budget

    def compute(self, config, budget, *args, **kwargs):
        clean_config = {k: (None if v == "None" else v) for k, v in config.items()}
        b = float(budget)

        # ✅ Non-linear Budget Mapping (log scaling)
        scale_factor = np.log1p(b - self.min_budget + 1) / np.log1p(self.max_budget - self.min_budget + 1)
        scale_factor = max(0.2, min(1.0, scale_factor))

        # ✅ Adaptive Learning Rate Scaling
        def adjust_lr(base_lr):
            return float(base_lr) * (1 / (scale_factor + 0.1))

        # ======== MODEL SETUP ========
        if self.model_name == "RandomForest":
            model = RandomForestClassifier(
                n_estimators=int(clean_config["n_estimators"] * scale_factor),
                max_depth=int(clean_config["max_depth"]),
                min_samples_split=int(clean_config["min_samples_split"]),
                min_samples_leaf=int(clean_config["min_samples_leaf"]),
                max_features=None if clean_config["max_features"] == "None" else clean_config["max_features"],
                bootstrap=clean_config["bootstrap"],
                random_state=42,
                n_jobs=-1
            )
        elif self.model_name == "XGBoost":
            model = XGBClassifier(
                n_estimators=700,
                max_depth=int(clean_config["max_depth"]),
                learning_rate=adjust_lr(clean_config["learning_rate"]),
                subsample=float(clean_config["subsample"]),
                colsample_bytree=float(clean_config["colsample_bytree"]),
                gamma=float(clean_config["gamma"]),
                reg_alpha=float(clean_config["reg_alpha"]),
                reg_lambda=float(clean_config["reg_lambda"]),
                use_label_encoder=False,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42
            )
        elif self.model_name == "LightGBM":
            model = LGBMClassifier(
                n_estimators=700,
                max_depth=int(clean_config["max_depth"]),
                learning_rate=adjust_lr(clean_config["learning_rate"]),
                num_leaves=int(clean_config["num_leaves"]),
                feature_fraction=float(clean_config["feature_fraction"]),
                bagging_fraction=float(clean_config["bagging_fraction"]),
                bagging_freq=int(clean_config["bagging_freq"]),
                min_child_samples=int(clean_config["min_child_samples"]),
                reg_alpha=float(clean_config["reg_alpha"]),
                reg_lambda=float(clean_config["reg_lambda"]),
                random_state=42,
                n_jobs=-1
            )
        elif self.model_name == "CatBoost":
            model = CatBoostClassifier(
                iterations=700,
                depth=int(clean_config["depth"]),
                learning_rate=adjust_lr(clean_config["learning_rate"]),
                l2_leaf_reg=float(clean_config["l2_leaf_reg"]),
                bagging_temperature=float(clean_config["bagging_temperature"]),
                border_count=int(clean_config["border_count"]),
                verbose=0,
                random_state=42
            )

        # ======== Evaluation ========
        cv = StratifiedKFold(n_splits=15, shuffle=True, random_state=42)
        scores = cross_val_score(model, self.X, self.y, cv=cv, scoring="roc_auc", n_jobs=-1)
        mean_auc = np.mean(scores)

        return {"loss": 1 - mean_auc, "info": {"roc_auc": mean_auc, "budget": budget}}


# ======== RUN BOHB ========
def run_bohb(model_name, X, y, n_iterations=60, min_budget=3, max_budget=25):
    sock = socket.socket()
    sock.bind(('', 0))
    free_port = sock.getsockname()[1]
    sock.close()

    NS = hpns.NameServer(run_id=model_name, host="127.0.0.1", port=free_port)
    ns_host, ns_port = NS.start()

    worker = ModelWorker(model_name, X, y, min_budget=min_budget, max_budget=max_budget,
                         nameserver=ns_host, nameserver_port=ns_port, run_id=model_name)
    worker.run(background=True)

    cs = get_configspace(model_name)
    bohb = BOHB(configspace=cs, run_id=model_name,
                nameserver=ns_host, nameserver_port=ns_port,
                min_budget=min_budget, max_budget=max_budget)

    res = bohb.run(n_iterations=n_iterations)
    bohb.shutdown(shutdown_workers=True)
    NS.shutdown()

    id2config = res.get_id2config_mapping()
    best = res.get_incumbent_id()
    best_conf = id2config[best]["config"]
    best_score = 1 - res.get_runs_by_id(best)[-1].loss
    return model_name, best_conf, best_score


# ======== MAIN ========
if __name__ == "__main__":
    results = []
    for model in ["RandomForest", "XGBoost", "LightGBM", "CatBoost"]:
        print(f"\n🚀 Starting Advanced BOHB optimization for {model} ...")
        name, config, auc = run_bohb(model, X_scaled, y,
                                     n_iterations=60, min_budget=3, max_budget=25)
        results.append((name, auc, config))

    print("\n" + "="*100)
    print("🏁 FINAL ADVANCED BOHB RESULTS")
    print("="*100)
    for name, auc, config in results:
        print(f"\n🔹 {name}\n   ➤ Best ROC-AUC: {auc:.4f}\n   ➤ Config: {config}")
    print("\n✅ Completed successfully!")
