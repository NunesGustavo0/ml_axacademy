import numpy as np
import pandas as pd
from sklearn.preprocessing import (StandardScaler, OneHotEncoder)
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

sns.set_theme(style="whitegrid", palette="Set2")

df = pd.read_csv("dados_completos.csv")

num_cols = ["idade", "tempo_atendimento_min", "score_risco"]
cat_cols = ["prioridade", "canal", "solicitante"]

preprocessador = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols)
    ]
)

X = preprocessador.fit_transform(df[num_cols + cat_cols])

nn = NearestNeighbors(n_neighbors=5)
nn.fit(X)
distancias, _ = nn.kneighbors(X)
dist_ordenada = np.sort(distancias[:, -1])

fig, ax = plt.subplots(figsize=(8,4))
ax.plot(dist_ordenada)
ax.set_xlabel("Pontos ordenados")
ax.set_ylabel("distancia entre 5 vizinhos")
ax.set_title("Grafico k-distâncias (para estmar eps)")
ax.axhline(y=1.5, color="grey", linestyle="--", label="eps cand")
ax.legend()
plt.tight_layout()
plt.savefig("clustering_kdist.png", dpi=150)
plt.show()

dbscan = DBSCAN(eps=1.5, min_samples=5)
df["cluster_bdscan"] = dbscan.fit_predict(X)

n_clusters = len(set(df["cluster_dbscan"])) - (1 if -1 in df["cluster_dbscan"].values else 0)
n_ruido = (df["cluster_dbscan"] == -1).sum()
print(f"clusters encontrados: {n_clusters}")
print(f"Ruidos encontrados: {n_ruido}")
print(f"Porcentagem de ruidos na amostra geral: {(n_ruido / len(df)) * 100:.2f}%")