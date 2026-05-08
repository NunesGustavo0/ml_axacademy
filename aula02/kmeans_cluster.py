from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
from sklearn.preprocessing import (StandardScaler, OneHotEncoder)
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
import seaborn as sns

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
print(f"matriz de features: {X.shape}")

inercias = []
K_range = range(2, 10)

for k in K_range:
    modelo = KMeans(
        n_clusters=k, random_state=42, n_init=10
    )
    modelo.fit(X)
    inercias.append(modelo.inertia_)

fig, ax = plt.subplots(figsize=(8,4))
ax.plot(K_range, inercias, "o-", color="#A50034")
ax.set_title("Regra do cotovelo")
ax.set_xlabel("Numero de clusters")
ax.set_ylabel("Inercia de movimentos de clusters")
ax.set_xticks(list(K_range))
plt.tight_layout()
plt.savefig("clustering_cotovelo.png", dpi=150)
plt.show()

# Classificação de silhuera
silhouette = []

for k in K_range:
    modelo = KMeans(
        n_clusters=k, random_state=42, n_init=10
    )
    labels = modelo.fit_predict(X)
    sil = silhouette_score(X, labels)
    silhouette.append(sil)

fig, ax = plt.subplots(figsize=(8,4))
ax.bar(K_range, silhouette, color="#A50034")
ax.set_title("Regra da silhouoeta")
ax.set_xlabel("Numero de clusters")
ax.set_ylabel("Escore da silhouta")
ax.set_xticks(list(K_range))
plt.tight_layout()
plt.savefig("clustering_silhoutes.png", dpi=150)
plt.show()

K_FINAL = 4

kmeans = KMeans(
    n_clusters=K_FINAL, random_state=42, n_init=10
)

df["cluster_kmeans"] = kmeans.fit_predict(X)
print(df["cluster_kmeans"].value_counts().sort_index())