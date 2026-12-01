"""Entrena un clasificador de falsas alarmas y registra el experimento en MLflow.

Uso:  python -m src.entrenar --n-estimators 200 --max-depth 6
"""
import argparse
import json
from pathlib import Path

import joblib
import mlflow
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.datos import CATEGORICAS, cargar, limpiar, variables


def construir_modelo(n_estimators: int, max_depth: int) -> Pipeline:
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)],
                             remainder="passthrough")
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                 random_state=42, n_jobs=-1)
    return Pipeline([("prep", prep), ("clf", clf)])


def entrenar(n_estimators: int = 200, max_depth: int = 6, ruta: str = "data/eventos_alarma.csv",
             salida: str = "artefactos") -> dict:
    X, y = variables(limpiar(cargar(ruta)))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    mlflow.set_experiment("falsas-alarmas")
    with mlflow.start_run():
        modelo = construir_modelo(n_estimators, max_depth).fit(X_tr, y_tr)
        prob = modelo.predict_proba(X_te)[:, 1]
        metricas = {"f1": f1_score(y_te, prob >= 0.5), "auc": roc_auc_score(y_te, prob)}
        mlflow.log_params({"n_estimators": n_estimators, "max_depth": max_depth})
        mlflow.log_metrics(metricas)
        Path(salida).mkdir(exist_ok=True)
        joblib.dump(modelo, f"{salida}/modelo.joblib")
        Path(f"{salida}/metricas.json").write_text(json.dumps(metricas, indent=2))
        mlflow.log_artifacts(salida)
        mlflow.sklearn.log_model(modelo, "modelo")
    print(json.dumps(metricas, indent=2))
    return metricas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=6)
    a = ap.parse_args()
    entrenar(a.n_estimators, a.max_depth)
