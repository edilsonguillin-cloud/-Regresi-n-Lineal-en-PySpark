"""
Entrena una regresión lineal con PySpark en local y guarda:
- reports_spark/metrics.json       (rmse, mae, r2)
- reports_spark/coefficients.json  (intercept + coeficientes)
- reports_spark/coefficients_ranked.json (coeficientes ordenados por |impacto|)
- reports_spark/exploration.json   (shape, columnas y describe resumido)

Cumple rúbrica:
- Exploración del dataset (schema, show, describe)
- FE explícito: load_per_server y traffic_per_server se (re)calculan en el script
- Pipeline MLlib: VectorAssembler + LinearRegression
- Evaluación: RMSE, MAE, R²
- Interpretación: ranking de coeficientes + JSON

Nota: En Windows se omite el guardado del modelo para evitar dependencia de HADOOP_HOME/winutils.exe.
"""

import argparse, os, json

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.sql.types import DoubleType

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator


def start_spark(app_name="DC Energy Regression"):
    # Fuerza Spark local para Windows + PySpark vía pip
    return (
        SparkSession.builder
        .master("local[*]")
        .appName(app_name)
        .config("spark.ui.showConsoleProgress", "true")
        .getOrCreate()
    )


def cast_to_double(df, cols):
    for c in cols:
        df = df.withColumn(c, col(c).cast(DoubleType()))
    return df


def main(args):
    spark = start_spark()
    try:
        input_csv = args.input
        outdir = args.output
        os.makedirs(outdir, exist_ok=True)

        label_col = "energy_consumption_kwh"
        base_cols = [
            "num_servers_active",
            "avg_cpu_usage",
            "avg_mem_usage",
            "network_traffic_gbps",
            "ambient_temp_c",
            "cooling_efficiency",
        ]

        # 1) Leer CSV
        df = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "true")
            .csv(input_csv)
        )

        # === Exploración rápida (para rúbrica) ===
        print("=== Exploración: primeras 5 filas ===")
        df.show(5, truncate=False)
        print("=== Schema ===")
        df.printSchema()
        row_count = df.count()
        print(f"Filas: {row_count} | Columnas: {len(df.columns)}")

        print("=== Descriptivos de columnas clave ===")
        desc_df = df.select(base_cols + [label_col]).describe()
        desc_df.show(truncate=False)
        # Guardar exploración a JSON (sin pandas)
        exploration = {
            "rows": row_count,
            "columns": df.columns,
            "describe": [row.asDict(recursive=True) for row in desc_df.collect()]
        }
        with open(os.path.join(outdir, "exploration.json"), "w", encoding="utf-8") as f:
            json.dump(exploration, f, indent=2, ensure_ascii=False)

        # 2) FE explícito EXACTO (según hoja del docente):
        #    traffic_per_server = network_traffic_gbps / num_servers_active  (evita /0)
        #    load_per_server    = avg_cpu_usage * num_servers_active
        df = df.withColumn(
            "traffic_per_server",
            col("network_traffic_gbps") /
            when(col("num_servers_active") == 0, 1).otherwise(col("num_servers_active"))
        ).withColumn(
            "load_per_server",
            col("avg_cpu_usage") * col("num_servers_active")
        )

        feature_cols = base_cols + ["load_per_server", "traffic_per_server"]

        # 3) Tipos y limpieza
        df = cast_to_double(df, feature_cols + [label_col]).na.drop(subset=feature_cols + [label_col])

        # 4) Pipeline MLlib: assembler + regresión lineal
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        lr = LinearRegression(featuresCol="features", labelCol=label_col)
        pipeline = Pipeline(stages=[assembler, lr])

        # 5) Split 80/20 y entrenamiento
        train, test = df.randomSplit([0.8, 0.2], seed=42)
        pipeline_model = pipeline.fit(train)

        # Extrae el modelo LR para coeficientes/intercepto
        lr_model = pipeline_model.stages[-1]

        # 6) Evaluación
        preds = pipeline_model.transform(test).select(col(label_col).alias("label"), "prediction")
        rmse = RegressionEvaluator(metricName="rmse", labelCol="label", predictionCol="prediction").evaluate(preds)
        mae  = RegressionEvaluator(metricName="mae",  labelCol="label", predictionCol="prediction").evaluate(preds)
        r2   = RegressionEvaluator(metricName="r2",   labelCol="label", predictionCol="prediction").evaluate(preds)

        # Evidencias en consola
        print(f"RMSE: {rmse:.6f}")
        print(f"MAE : {mae:.6f}")
        print(f"R2  : {r2:.6f}")

        # 7) Guardar métricas y coeficientes
        with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"rmse": float(rmse), "mae": float(mae), "r2": float(r2)}, f, indent=2, ensure_ascii=False)

        coefs = list(lr_model.coefficients)
        coef_map = {name: float(val) for name, val in zip(feature_cols, coefs)}
        with open(os.path.join(outdir, "coefficients.json"), "w", encoding="utf-8") as f:
            json.dump({"intercept": float(lr_model.intercept), "coefficients": coef_map}, f, indent=2, ensure_ascii=False)

        # Ranking por |coeficiente|
        ranked = sorted(coef_map.items(), key=lambda kv: abs(kv[1]), reverse=True)
        print("=== Ranking de coeficientes por |impacto| ===")
        for name, val in ranked:
            print(f"{name:>22}: {val:+.6f}")
        with open(os.path.join(outdir, "coefficients_ranked.json"), "w", encoding="utf-8") as f:
            json.dump(ranked, f, indent=2, ensure_ascii=False)

        # 8) Guardado del modelo (omitido en Windows)
        if os.name != "nt":
            try:
                pipeline_model.write().overwrite().save(os.path.join(outdir, "model"))
            except Exception as e:
                print("Aviso: no se guardó el modelo:", e)
        else:
            print("Aviso: omitiendo model.save() en Windows (sin HADOOP_HOME/winutils).")

        print(f"OK. Archivos escritos en: {os.path.abspath(outdir)}")

    finally:
        spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True, help="Ruta al CSV de entrada")
    p.add_argument("--output", default="reports_spark", help="Carpeta de salida")
    args = p.parse_args()
    main(args)
