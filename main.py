# ============================================================
# ANÁLISIS DE INGRESOS MUNICIPALES
# Enfoque: Minería de Datos + Valor para el Negocio
# Años base: 2019, 2020, 2021
# Predicción: 2022 y 2023
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ------------------------------------------------------------
# Configuración inicial
# ------------------------------------------------------------

os.makedirs("output", exist_ok=True)

sns.set_theme(style="whitegrid")

files = {
    "2019": "data/totales-finales-balance-presupuestario-de-ingresos-ano-2019-municipal.xls",
    "2020": "data/totales-finales-balance-presupuestario-de-ingresos-ano-2020-municipal.xls",
    "2021": "data/totales-finales-balance-presupuestario-de-ingresos-ano-2021municipal.xls"
}

orden_meses = [
    "ENERO", "FEBRERO", "MARZO", "ABRIL", "MAYO", "JUNIO",
    "JULIO", "AGOSTO", "SEPTIEMBRE", "OCTUBRE", "NOVIEMBRE", "DICIEMBRE"
]

mapa_meses = {
    "ENERO": 1,
    "FEBRERO": 2,
    "MARZO": 3,
    "ABRIL": 4,
    "MAYO": 5,
    "JUNIO": 6,
    "JULIO": 7,
    "AGOSTO": 8,
    "SEPTIEMBRE": 9,
    "OCTUBRE": 10,
    "NOVIEMBRE": 11,
    "DICIEMBRE": 12
}

columnas = [
    "mes", "etiqueta", "presupuesto_inicial", "presupuesto_vigente",
    "saldo_presupuesto", "porcentaje_ejecucion",
    "devengado_parcial", "devengado_acumulado",
    "percibido_parcial", "percibido_acumulado",
    "por_percibir"
]

# ------------------------------------------------------------
# Función para limpiar valores numéricos
# ------------------------------------------------------------

def limpiar_numero(valor):
    """
    Convierte valores financieros a número.
    Maneja puntos, comas, textos vacíos y valores nulos.
    """
    if pd.isna(valor):
        return 0

    if isinstance(valor, str):
        valor = valor.strip()
        valor = valor.replace(".", "")
        valor = valor.replace(",", ".")
        valor = valor.replace("%", "")

        if valor == "":
            return 0

    try:
        return float(valor)
    except:
        return 0


# ------------------------------------------------------------
# Cargar, limpiar y consolidar datos
# ------------------------------------------------------------

def cargar_datos(files):
    df_total = pd.DataFrame()

    for year, path in files.items():
        print(f"Cargando archivo del año {year}: {path}")

        df = pd.read_excel(path, skiprows=5)
        df = df[df.columns[:11]]
        df.columns = columnas

        # Normalizar texto
        df["mes"] = df["mes"].astype(str).str.strip().str.upper()
        df["etiqueta"] = df["etiqueta"].astype(str).str.strip().str.upper()

        # Filtrar solo totales finales
        df = df[df["etiqueta"] == "TOTALES FINALES"]

        # Agregar año
        df["año"] = int(year)

        # Convertir columnas numéricas
        columnas_numericas = [
            "presupuesto_inicial", "presupuesto_vigente",
            "saldo_presupuesto", "porcentaje_ejecucion",
            "devengado_parcial", "devengado_acumulado",
            "percibido_parcial", "percibido_acumulado",
            "por_percibir"
        ]

        for col in columnas_numericas:
            df[col] = df[col].apply(limpiar_numero)

        df_total = pd.concat([df_total, df], ignore_index=True)

    return df_total


df = cargar_datos(files)

# ------------------------------------------------------------
# Preparación del dataframe para minería de datos
# ------------------------------------------------------------

df["numero_mes"] = df["mes"].map(mapa_meses)

df = df.dropna(subset=["numero_mes"])

df["mes"] = pd.Categorical(
    df["mes"],
    categories=orden_meses,
    ordered=True
)

df = df.sort_values(["año", "numero_mes"]).reset_index(drop=True)

# Variable principal de análisis
columna_analisis = "percibido_acumulado"

# Crear variable de ingreso mensual real
# Diferencia del acumulado mes a mes dentro de cada año
df["ingreso_mensual_estimado"] = df.groupby("año")[columna_analisis].diff()

# En enero, el acumulado equivale al ingreso del mes
df["ingreso_mensual_estimado"] = df["ingreso_mensual_estimado"].fillna(df[columna_analisis])

# Cumplimiento presupuestario
df["cumplimiento_presupuesto"] = (
    df["percibido_acumulado"] / df["presupuesto_vigente"]
) * 100

df["cumplimiento_presupuesto"] = df["cumplimiento_presupuesto"].replace(
    [float("inf"), -float("inf")],
    0
).fillna(0)

# Variación porcentual mensual
df["variacion_mensual_pct"] = df.groupby("año")["ingreso_mensual_estimado"].pct_change() * 100
df["variacion_mensual_pct"] = df["variacion_mensual_pct"].fillna(0)

# Exportar dataset limpio
df.to_csv("output/dataset_limpio_ingresos.csv", index=False, encoding="utf-8-sig")
df.to_excel("output/dataset_limpio_ingresos.xlsx", index=False)

print("\nDataset consolidado:")
print(df.head())

print("\nResumen por año:")
print(df.groupby("año")[[columna_analisis, "ingreso_mensual_estimado"]].sum())

# ------------------------------------------------------------
# Indicadores de valor para el negocio
# ------------------------------------------------------------

resumen_negocio = df.groupby("año").agg(
    ingreso_total=("percibido_acumulado", "max"),
    ingreso_mensual_promedio=("ingreso_mensual_estimado", "mean"),
    presupuesto_vigente=("presupuesto_vigente", "max"),
    cumplimiento_promedio=("cumplimiento_presupuesto", "mean")
).reset_index()

resumen_negocio["crecimiento_anual_pct"] = resumen_negocio["ingreso_total"].pct_change() * 100
resumen_negocio["crecimiento_anual_pct"] = resumen_negocio["crecimiento_anual_pct"].fillna(0)

resumen_negocio.to_excel("output/resumen_valor_negocio.xlsx", index=False)

print("\nResumen de valor para el negocio:")
print(resumen_negocio)

# ------------------------------------------------------------
# Gráfico 1: Evolución de ingresos acumulados
# ------------------------------------------------------------

plt.figure(figsize=(14, 7))
sns.lineplot(
    data=df,
    x="mes",
    y="percibido_acumulado",
    hue="año",
    marker="o"
)

plt.title("Evolución de Ingresos Percibidos Acumulados")
plt.xlabel("Mes")
plt.ylabel("Ingresos acumulados CLP")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("output/01_evolucion_ingresos_acumulados.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Gráfico 2: Ingreso mensual estimado
# ------------------------------------------------------------

plt.figure(figsize=(14, 7))
sns.barplot(
    data=df,
    x="mes",
    y="ingreso_mensual_estimado",
    hue="año"
)

plt.title("Ingreso Mensual Estimado por Año")
plt.xlabel("Mes")
plt.ylabel("Ingreso mensual estimado CLP")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("output/02_ingreso_mensual_estimado.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Gráfico 3: Heatmap de ingresos acumulados
# ------------------------------------------------------------

heatmap_data = df.pivot_table(
    index="mes",
    columns="año",
    values="percibido_acumulado",
    observed=False
)

plt.figure(figsize=(10, 6))
sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu"
)

plt.title("Mapa de Calor de Ingresos Percibidos Acumulados")
plt.xlabel("Año")
plt.ylabel("Mes")
plt.tight_layout()
plt.savefig("output/03_heatmap_ingresos.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Gráfico 4: Cumplimiento presupuestario
# ------------------------------------------------------------

plt.figure(figsize=(14, 7))
sns.lineplot(
    data=df,
    x="mes",
    y="cumplimiento_presupuesto",
    hue="año",
    marker="o"
)

plt.axhline(100, linestyle="--", label="Meta 100%")
plt.title("Cumplimiento Presupuestario por Mes")
plt.xlabel("Mes")
plt.ylabel("Cumplimiento presupuestario (%)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("output/04_cumplimiento_presupuestario.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Gráfico 5: Boxplot para detectar variabilidad
# ------------------------------------------------------------

plt.figure(figsize=(12, 6))
sns.boxplot(
    data=df,
    x="año",
    y="ingreso_mensual_estimado"
)

plt.title("Distribución de Ingresos Mensuales por Año")
plt.xlabel("Año")
plt.ylabel("Ingreso mensual estimado CLP")
plt.tight_layout()
plt.savefig("output/05_boxplot_ingresos_mensuales.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Clustering de meses según comportamiento financiero
# ------------------------------------------------------------

df_cluster = df[[
    "año",
    "mes",
    "numero_mes",
    "ingreso_mensual_estimado",
    "percibido_acumulado",
    "cumplimiento_presupuesto",
    "variacion_mensual_pct"
]].copy()

features_cluster = [
    "ingreso_mensual_estimado",
    "percibido_acumulado",
    "cumplimiento_presupuesto",
    "variacion_mensual_pct"
]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_cluster[features_cluster])

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_cluster["cluster"] = kmeans.fit_predict(X_scaled)

df_cluster.to_excel("output/clusters_ingresos.xlsx", index=False)

plt.figure(figsize=(14, 7))
sns.scatterplot(
    data=df_cluster,
    x="numero_mes",
    y="ingreso_mensual_estimado",
    hue="cluster",
    style="año",
    s=120
)

plt.title("Clusters de Comportamiento de Ingresos Mensuales")
plt.xlabel("Número de mes")
plt.ylabel("Ingreso mensual estimado CLP")
plt.grid(True)
plt.tight_layout()
plt.savefig("output/06_clusters_ingresos.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Modelo predictivo básico para 2022 y 2023
# ------------------------------------------------------------

df_modelo = df[[
    "año",
    "numero_mes",
    "ingreso_mensual_estimado",
    "percibido_acumulado"
]].copy()

# Variable temporal simple
df_modelo["periodo"] = ((df_modelo["año"] - df_modelo["año"].min()) * 12) + df_modelo["numero_mes"]

X = df_modelo[["año", "numero_mes", "periodo"]]
y = df_modelo["ingreso_mensual_estimado"]

modelo = LinearRegression()
modelo.fit(X, y)

y_pred_train = modelo.predict(X)
r2 = r2_score(y, y_pred_train)

print(f"\nR2 del modelo predictivo básico: {round(r2, 4)}")

# Crear meses futuros 2022 y 2023
futuros = []

for year in [2022, 2023]:
    for mes_nombre, mes_numero in mapa_meses.items():
        periodo = ((year - df_modelo["año"].min()) * 12) + mes_numero

        futuros.append({
            "año": year,
            "mes": mes_nombre,
            "numero_mes": mes_numero,
            "periodo": periodo
        })

df_futuro = pd.DataFrame(futuros)

df_futuro["ingreso_mensual_predicho"] = modelo.predict(
    df_futuro[["año", "numero_mes", "periodo"]]
)

# Evitar valores negativos
df_futuro["ingreso_mensual_predicho"] = df_futuro["ingreso_mensual_predicho"].clip(lower=0)

# Calcular acumulado predicho
df_futuro["percibido_acumulado_predicho"] = df_futuro.groupby("año")[
    "ingreso_mensual_predicho"
].cumsum()

df_futuro["mes"] = pd.Categorical(
    df_futuro["mes"],
    categories=orden_meses,
    ordered=True
)

df_futuro = df_futuro.sort_values(["año", "numero_mes"])

df_futuro.to_excel("output/prediccion_ingresos_2022_2023.xlsx", index=False)

print("\nPredicción 2022 y 2023:")
print(df_futuro.head(24))

# ------------------------------------------------------------
# Gráfico 7: Predicción 2022 y 2023
# ------------------------------------------------------------

df_real = df[["año", "mes", "numero_mes", "percibido_acumulado"]].copy()
df_real["tipo"] = "Real"
df_real = df_real.rename(columns={
    "percibido_acumulado": "ingreso_acumulado"
})

df_pred = df_futuro[[
    "año",
    "mes",
    "numero_mes",
    "percibido_acumulado_predicho"
]].copy()

df_pred["tipo"] = "Predicción"
df_pred = df_pred.rename(columns={
    "percibido_acumulado_predicho": "ingreso_acumulado"
})

df_comparativo = pd.concat([df_real, df_pred], ignore_index=True)

plt.figure(figsize=(14, 7))
sns.lineplot(
    data=df_comparativo,
    x="mes",
    y="ingreso_acumulado",
    hue="año",
    style="tipo",
    marker="o"
)

plt.title("Ingresos Reales 2019-2021 y Predicción 2022-2023")
plt.xlabel("Mes")
plt.ylabel("Ingreso acumulado CLP")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("output/07_prediccion_2022_2023.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Gráfico 8: Comparación crecimiento anual
# ------------------------------------------------------------

resumen_prediccion = df_futuro.groupby("año").agg(
    ingreso_total_predicho=("percibido_acumulado_predicho", "max"),
    ingreso_mensual_promedio_predicho=("ingreso_mensual_predicho", "mean")
).reset_index()

resumen_prediccion.to_excel("output/resumen_prediccion_2022_2023.xlsx", index=False)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=resumen_negocio,
    x="año",
    y="ingreso_total"
)

plt.title("Ingreso Total Real por Año")
plt.xlabel("Año")
plt.ylabel("Ingreso total CLP")
plt.tight_layout()
plt.savefig("output/08_ingreso_total_real.png", dpi=300)
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(
    data=resumen_prediccion,
    x="año",
    y="ingreso_total_predicho"
)

plt.title("Ingreso Total Predicho 2022 y 2023")
plt.xlabel("Año")
plt.ylabel("Ingreso total predicho CLP")
plt.tight_layout()
plt.savefig("output/09_ingreso_total_predicho.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Conclusiones automáticas simples
# ------------------------------------------------------------

print("\n================ CONCLUSIONES DE NEGOCIO ================")

mejor_año = resumen_negocio.loc[resumen_negocio["ingreso_total"].idxmax()]
menor_año = resumen_negocio.loc[resumen_negocio["ingreso_total"].idxmin()]

print(f"Mayor ingreso real observado: {int(mejor_año['año'])}")
print(f"Menor ingreso real observado: {int(menor_año['año'])}")

ultimo_real = resumen_negocio.iloc[-1]["ingreso_total"]
pred_2022 = resumen_prediccion[resumen_prediccion["año"] == 2022]["ingreso_total_predicho"].values[0]
pred_2023 = resumen_prediccion[resumen_prediccion["año"] == 2023]["ingreso_total_predicho"].values[0]

crecimiento_2022 = ((pred_2022 - ultimo_real) / ultimo_real) * 100
crecimiento_2023 = ((pred_2023 - pred_2022) / pred_2022) * 100

print(f"Crecimiento estimado 2022 vs 2021: {round(crecimiento_2022, 2)}%")
print(f"Crecimiento estimado 2023 vs 2022: {round(crecimiento_2023, 2)}%")

print("\nArchivos generados en carpeta output:")
print("- dataset_limpio_ingresos.csv")
print("- dataset_limpio_ingresos.xlsx")
print("- resumen_valor_negocio.xlsx")
print("- clusters_ingresos.xlsx")
print("- prediccion_ingresos_2022_2023.xlsx")
print("- gráficos PNG del 01 al 09")