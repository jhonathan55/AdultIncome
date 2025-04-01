import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import os
os.makedirs("output", exist_ok=True)

# 📁 Ruta a los archivos
files = {
    "2019": "data/totales-finales-balance-presupuestario-de-ingresos-ano-2019-municipal.xls",
    "2020": "data/totales-finales-balance-presupuestario-de-ingresos-ano-2020-municipal.xls",
    "2021": "data/totales-finales-balance-presupuestario-de-ingresos-ano-2021-municipal.xls"
}

# 🧹 Cargar y limpiar los datos
def cargar_datos(files):
    df_all = pd.DataFrame()
    for year, path in files.items():
        df = pd.read_excel(path, skiprows=5)  # Lee archivo
        df = df[df.columns[:11]]  # Tomar solo las columnas relevantes

        df.columns = [
            "mes", "etiqueta", "presupuesto_inicial", "presupuesto_vigente",
            "saldo_presupuesto", "porcentaje_ejecucion",
            "devengado_parcial", "devengado_acumulado",
            "percibido_parcial", "percibido_acumulado",
            "por_percibir"
        ]

        df = df[df["etiqueta"] == "TOTALES FINALES"]  # Filtra solo totales
        df["año"] = int(year)  # Asigna el año actual
        df_all = pd.concat([df_all, df], ignore_index=True)  # Agrega al conjunto
    return df_all
# Cargar los datos

df = cargar_datos(files)
print(df["año"].value_counts())

# 📊 Vista previa de los datos
print("Columnas encontradas:", df.columns.tolist())

print(df.head())
 # Filtrar solo totales mensuales
df = df[df["etiqueta"] == "TOTALES FINALES"]

# ✅ Ajuste según estructura real
# Suponiendo columnas como: 'Mes', 'Total Ingresos'
df.rename(columns=lambda x: x.strip().lower().replace(" ", "_"), inplace=True)

# 💡 Revisar si existe la columna 'total_ingresos'
columna_analisis = "percibido_acumulado"

if columna_analisis not in df.columns:
    print(f"❌ No se encontró la columna '{columna_analisis}'.")
    exit()



# 🔍 Análisis exploratorio
plt.figure(figsize=(12, 6))
sns.lineplot(data=df, x="mes", y=columna_analisis, hue="año", marker="o")
plt.title("Evolución de Ingresos Municipales (Puerto Montt)")
plt.xlabel("Mes")
plt.ylabel("Total de Ingresos")
plt.grid(True)
plt.legend(title="Año")
plt.tight_layout()
plt.show()

# 📈 Clustering (por ingreso mensual)
df_cluster = df.groupby(["año", "mes"])[columna_analisis].sum().reset_index()
X = df_cluster[[columna_analisis]]

orden_meses = [
    "ENERO", "FEBRERO", "MARZO", "ABRIL", "MAYO", "JUNIO",
    "JULIO", "AGOSTO", "SEPTIEMBRE", "OCTUBRE", "NOVIEMBRE", "DICIEMBRE"
]

df["mes"] = pd.Categorical(df["mes"].str.upper(), categories=orden_meses, ordered=True)
df_cluster["mes"] = pd.Categorical(df_cluster["mes"].str.upper(), categories=orden_meses, ordered=True)
df_cluster.sort_values(by=["año", "mes"], inplace=True)
df_cluster.reset_index(drop=True, inplace=True)
# Normalizar los datos
kmeans = KMeans(n_clusters=3, random_state=42)
df_cluster["cluster"] = kmeans.fit_predict(X)

# 🎨 Visualización de Clusters
plt.figure(figsize=(10, 5))
sns.scatterplot(data=df_cluster, x="mes", y=columna_analisis, hue="cluster", palette="Set1")
plt.title("Clusters de Ingresos Mensuales")
plt.xlabel("Mes")
plt.ylabel("Total de Ingresos")
plt.grid(True)
plt.savefig("output/cluster_ingresos.png", dpi=300)
plt.show()
#guardar el grafico en formato png

print("📊 Evolución de Ingresos Percibidos Acumulados (2019–2021)")
plt.figure(figsize=(14, 7))
sns.lineplot(data=df, x="mes", y=columna_analisis, hue="año", marker="o", palette="muted")
for i in range(df.shape[0]):
    plt.text(
        x=i % 12,
        y=df[columna_analisis].iloc[i] + 1e8,
        s=str(round(df[columna_analisis].iloc[i]/1e9, 2)) + "B",
        fontsize=8,
        ha='center'
    )
plt.title("Evolución de Ingresos Percibidos Acumulados (2019–2021)")
plt.xlabel("Mes")
plt.ylabel("Ingresos (CLP)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("output/evolucion_ingresos.png", dpi=300)
plt.show()

plt.figure(figsize=(14, 6))
sns.barplot(data=df, x="mes", y=columna_analisis, hue="año", palette="Set2")
plt.title("Comparación de Ingresos Percibidos Acumulados por Mes")
plt.xlabel("Mes")
plt.ylabel("Ingresos (CLP)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.grid(True)
plt.savefig("output/Grafico_barras_por_año.png", dpi=300)
plt.show()

heatmap_data = df.pivot_table(index="mes", columns="año", values=columna_analisis,observed=False)
plt.figure(figsize=(10, 6))
sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="YlGnBu")
plt.title("Mapa de Calor de Ingresos Percibidos Acumulados")
plt.ylabel("Mes")
plt.xlabel("Año")
plt.tight_layout()
plt.savefig("output/Mapa_calor.png", dpi=300)
plt.show()


