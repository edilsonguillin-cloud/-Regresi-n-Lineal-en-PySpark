#!/usr/bin/env python3
# Baseline de Regresión Lineal (scikit-learn) para consumo energético
import os, json, argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def main(input_csv, outdir):
    df = pd.read_csv(input_csv)

    # === FE explícito según hoja del docente ===
    # traffic_per_server = network_traffic_gbps / num_servers_active (evitar /0)
    # load_per_server    = avg_cpu_usage * num_servers_active
    df["traffic_per_server"] = df["network_traffic_gbps"] / df["num_servers_active"].replace(0, np.nan)
    df["load_per_server"]    = df["avg_cpu_usage"] * df["num_servers_active"]

    target = "energy_consumption_kwh"
    features = [
        "num_servers_active",
        "avg_cpu_usage",
        "avg_mem_usage",
        "network_traffic_gbps",
        "ambient_temp_c",
        "cooling_efficiency",
        "load_per_server",
        "traffic_per_server",
    ]

    # Forzar numéricos y limpiar
    for c in features + [target]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=features + [target]).copy()

    X = df[features].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    lr = LinearRegression().fit(X_train, y_train)
    y_pred = lr.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae  = float(mean_absolute_error(y_test, y_pred))
    r2   = float(r2_score(y_test, y_pred))

    coeffs = dict(zip(features, [float(c) for c in lr.coef_]))
    intercept = float(lr.intercept_)

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"rmse": rmse, "mae": mae, "r2": r2}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(outdir, "coefficients.json"), "w", encoding="utf-8") as f:
        json.dump({"intercept": intercept, "coefficients": coeffs}, f, indent=2, ensure_ascii=False)

    # Consola (evidencia)
    print("RMSE:", rmse); print("MAE:", mae); print("R2:", r2)
    print("INTERCEPT:", intercept); print("COEFS:", coeffs)

    # (Opcional) Top 5 por impacto absoluto
    top5 = sorted(coeffs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    print("TOP5|abs(coef):", top5)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="Dataset__datacenter_energy_csv.csv")
    p.add_argument("--output", default="reports")
    args = p.parse_args()
    main(args.input, args.output)
