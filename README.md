# Predicción de Consumo Energético en Centros de Datos

Este paquete contiene todo lo necesario para tu ejercicio: dataset, scripts, reportes JSON, informe (DOCX) y diapositivas (PPTX).

## Estructura
- `Dataset__datacenter_energy_csv.csv` – dataset de entrada
- `datacenter_energy_pyspark_regression.py` – script oficial con PySpark/MLlib
- `datacenter_energy_sklearn_baseline.py` – script alternativo sin Spark (scikit-learn)
- `reports/metrics.json` – métricas (RMSE, MAE, R²) obtenidas con el baseline
- `reports/coefficients.json` – coeficientes e intercepto del baseline
- `Informe_Completo_Datacenter_Energy.docx` – informe editable
- `Slides_Presentacion_Datacenter_Energy.pptx` – presentación en 5 diapositivas

## Ejecución rápida (PySpark)
1. Instala Java (Temurin 11/17) y configura `JAVA_HOME` y `PATH`.
2. Crea y activa entorno:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install pyspark
   ```
3. Ejecuta:
   ```
   python datacenter_energy_pyspark_regression.py --input Dataset__datacenter_energy_csv.csv --output reports
   ```

## Ejecución rápida (scikit-learn, sin Spark)
```
python -m venv .venv
.venv\Scripts\activate
pip install numpy pandas scikit-learn
python datacenter_energy_sklearn_baseline.py --input Dataset__datacenter_energy_csv.csv --output reports
```

## Resultados actuales (baseline con tu dataset)
- RMSE: 39.79
- MAE: 29.69
- R²: 0.9362

Coeficientes:
{
  "num_servers_active": 0.948580335749829,
  "avg_cpu_usage": 4.099147003164409,
  "avg_mem_usage": 2.437035215882748,
  "network_traffic_gbps": 1.2646967764246715,
  "ambient_temp_c": 3.8236032954912593,
  "cooling_efficiency": -58.731412917638636,
  "load_per_server": -0.001874903356801582,
  "traffic_per_server": 21.324377983455612
}

## Notas
- La variable objetivo es `energy_consumption_kwh`.
- Recomendaciones: optimizar enfriamiento (PUE), consolidar cargas, autoscaling/power capping, control térmico, renovar hardware eficiente.
