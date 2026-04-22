# ==============================================================
# BOHB Optimization for LOGREG, MLP, BiLSTM(2,3,5), BiGRU(2,3,5)
# - Includes all useful hyperparameters
# - 15-Fold Stratified CV
# - Reports both ACCURACY & ROC-AUC
# - Serpent Serialization Fix for numpy types
# ==============================================================

import os
import socket
import numpy as np
import pandas as pd
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import hpbandster.core.nameserver as hpns
from hpbandster.optimizers import BOHB
from hpbandster.core.worker import Worker
import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH
import serpent

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

# ======== PATCH serpent for numpy serialization ========
def serialize_numpy_str(serializer, obj, out, level):
    serializer._serialize(str(obj), out, level)
serpent.Serializer.dispatch[np.str_] = serialize_numpy_str

def serialize_numpy_int(serializer, obj, out, level):
    serializer._serialize(int(obj), out, level)
serpent.Serializer.dispatch[np.int32] = serialize_numpy_int
serpent.Serializer.dispatch[np.int64] = serialize_numpy_int

def serialize_numpy_float(serializer, obj, out, level):
    serializer._serialize(float(obj), out, level)
serpent.Serializer.dispatch[np.float32] = serialize_numpy_float
serpent.Serializer.dispatch[np.float64] = serialize_numpy_float


# ======== LOAD DATA ========
df = pd.read_csv("/Users/admin/Desktop/preprocessed.csv")
X = df.drop("Landslide", axis=1).values.astype(np.float32)
y = df["Landslide"].values.astype(np.int64)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert to torch tensors
X_tensor = torch.tensor(X_scaled)
y_tensor = torch.tensor(y)


# ======== MODEL DEFINITIONS ========
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(input_dim if len(layers) == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return torch.sigmoid(self.model(x)).squeeze()


class BiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                            dropout=dropout if num_layers > 1 else 0, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return torch.sigmoid(out).squeeze()


class BiGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers,
                          dropout=dropout if num_layers > 1 else 0, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        x = x.unsqueeze(1)
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return torch.sigmoid(out).squeeze()


# ======== CONFIG SPACES ========
def get_configspace(model_name):
    cs = CS.ConfigurationSpace()

    if model_name == "LOGREG":
        cs.add_hyperparameters([
            CSH.UniformFloatHyperparameter("C", 1e-4, 10.0, log=True),
            CSH.CategoricalHyperparameter("penalty", ["l2"]),
            CSH.CategoricalHyperparameter("solver", ["lbfgs", "saga"]),
            CSH.UniformFloatHyperparameter("tol", 1e-5, 1e-2, log=True)
        ])

    elif model_name == "MLP":
        cs.add_hyperparameters([
            CSH.UniformIntegerHyperparameter("hidden_dim", 32, 256),
            CSH.UniformIntegerHyperparameter("num_layers", 1, 5),
            CSH.UniformFloatHyperparameter("dropout", 0.1, 0.6),
            CSH.UniformFloatHyperparameter("lr", 1e-4, 1e-2, log=True),
            CSH.UniformIntegerHyperparameter("epochs", 20, 100)
        ])

    elif "BiLSTM" in model_name or "BiGRU" in model_name:
        cs.add_hyperparameters([
            CSH.UniformIntegerHyperparameter("hidden_dim", 32, 256),
            CSH.CategoricalHyperparameter("num_layers", [2, 3, 5]),
            CSH.UniformFloatHyperparameter("dropout", 0.1, 0.6),
            CSH.UniformFloatHyperparameter("lr", 1e-4, 1e-2, log=True),
            CSH.UniformIntegerHyperparameter("epochs", 20, 100)
        ])

    return cs


# ======== TRAIN FUNCTION ========
def train_torch_model(model, optimizer, criterion, X_train, y_train, X_val, y_val, epochs):
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        y_pred = model(X_train)
        loss = criterion(y_pred, y_train.float())
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_val)
        preds_bin = (preds > 0.5).int()
        acc = accuracy_score(y_val.cpu(), preds_bin.cpu())
        auc = roc_auc_score(y_val.cpu(), preds.cpu())
    return acc, auc


# ======== WORKER ========
class ModelWorker(Worker):
    def __init__(self, model_name, X, y, **kwargs):
        super().__init__(**kwargs)
        self.model_name = model_name
        self.X = X
        self.y = y

    def compute(self, config, budget, *args, **kwargs):
        X = self.X
        y = self.y
        cv = StratifiedKFold(n_splits=15, shuffle=True, random_state=42)
        accs, aucs = [], []

        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            X_train_t = torch.tensor(X_train, dtype=torch.float32)
            X_val_t = torch.tensor(X_val, dtype=torch.float32)
            y_train_t = torch.tensor(y_train, dtype=torch.float32)
            y_val_t = torch.tensor(y_val, dtype=torch.float32)

            input_dim = X_train.shape[1]

            # ====== LOGREG ======
            if self.model_name == "LOGREG":
                model = LogisticRegression(
                    C=config["C"], penalty=config["penalty"],
                    solver=config["solver"], tol=config["tol"],
                    max_iter=500, random_state=42
                )
                model.fit(X_train, y_train)
                preds = model.predict_proba(X_val)[:, 1]
                auc = roc_auc_score(y_val, preds)
                acc = accuracy_score(y_val, (preds > 0.5).astype(int))

            # ====== MLP ======
            elif self.model_name == "MLP":
                model = MLP(input_dim, config["hidden_dim"], config["num_layers"], config["dropout"])
                optimizer = optim.Adam(model.parameters(), lr=config["lr"])
                criterion = nn.BCELoss()
                acc, auc = train_torch_model(model, optimizer, criterion, X_train_t, y_train_t, X_val_t, y_val_t, config["epochs"])

            # ====== BiLSTM ======
            elif "BiLSTM" in self.model_name:
                model = BiLSTM(input_dim, config["hidden_dim"], config["num_layers"], config["dropout"])
                optimizer = optim.Adam(model.parameters(), lr=config["lr"])
                criterion = nn.BCELoss()
                acc, auc = train_torch_model(model, optimizer, criterion, X_train_t, y_train_t, X_val_t, y_val_t, config["epochs"])

            # ====== BiGRU ======
            elif "BiGRU" in self.model_name:
                model = BiGRU(input_dim, config["hidden_dim"], config["num_layers"], config["dropout"])
                optimizer = optim.Adam(model.parameters(), lr=config["lr"])
                criterion = nn.BCELoss()
                acc, auc = train_torch_model(model, optimizer, criterion, X_train_t, y_train_t, X_val_t, y_val_t, config["epochs"])

            accs.append(acc)
            aucs.append(auc)

        mean_acc = np.mean(accs)
        mean_auc = np.mean(aucs)
        return {"loss": 1 - mean_auc, "info": {"acc": mean_acc, "auc": mean_auc, "config": config}}


# ======== RUN BOHB ========
def run_bohb(model_name, X, y, n_iterations=20):
    sock = socket.socket()
    sock.bind(('', 0))
    port = sock.getsockname()[1]
    sock.close()

    NS = hpns.NameServer(run_id=model_name, host="127.0.0.1", port=port)
    ns_host, ns_port = NS.start()

    worker = ModelWorker(model_name, X, y, nameserver=ns_host, nameserver_port=ns_port, run_id=model_name)
    worker.run(background=True)

    cs = get_configspace(model_name)
    bohb = BOHB(configspace=cs, run_id=model_name, nameserver=ns_host, nameserver_port=ns_port, min_budget=3, max_budget=25)
    res = bohb.run(n_iterations=n_iterations)

    bohb.shutdown(shutdown_workers=True)
    NS.shutdown()

    id2config = res.get_id2config_mapping()
    best = res.get_incumbent_id()
    best_conf = id2config[best]["config"]
    best_auc = 1 - res.get_runs_by_id(best)[-1].loss
    info = res.get_runs_by_id(best)[-1].info
    return model_name, best_auc, info["acc"], best_conf


# ======== MAIN ========
if __name__ == "__main__":
    models = [
        "LOGREG", "MLP",
        "BiLSTM_2", "BiLSTM_3", "BiLSTM_5",
        "BiGRU_2", "BiGRU_3", "BiGRU_5"
    ]

    results = []
    for m in models:
        print(f"\n🚀 Starting BOHB for {m} ...")
        name, auc, acc, conf = run_bohb(m, X_scaled, y, n_iterations=30)
        results.append((name, auc, acc, conf))

    print("\n" + "="*100)
    print("🏁 FINAL BOHB RESULTS")
    print("="*100)
    for name, auc, acc, conf in results:
        print(f"\n🔹 {name}\n   ➤ Best AUC: {auc:.4f}\n   ➤ Best ACC: {acc:.4f}\n   ➤ Config: {conf}")
    print("\n✅ Completed successfully!")
