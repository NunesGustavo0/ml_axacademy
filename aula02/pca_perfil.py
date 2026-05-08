import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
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

pca = PCA(n_componentes=2, random_state=42)
X_2d = pca.fir_transform(X)

K_FINAL = 4

kmeans = KMeans(
    n_clusters=K_FINAL, random_state=42, n_init=10
)

df["cluster_kmeans"] = kmeans.fit_predict(X)
print(df["cluster_kmeans"].value_counts().sort_index())

fig, ax = plt.subplots(figsize=(8,4))
scatter = ax.scatter(
    X_2d[:, 0], X_2d[:, 1],
    c=df["cluster_kmeans"],
    cmap="Set2", alpha=0.6, edgecolors="grey",
    linewidths=0.3
)
ax.set_title("Regra da silhouoeta")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
ax.set_ylabel("PC1 ({pca.explained_variance_ratio_[1]:.1%})")
plt.colorbar(scatter, label="Cluster")
plt.tight_layout()
plt.savefig("clustering_silhoutes.png", dpi=150)
plt.show()

perfil = df.groupby("cluster_kmeans")[num_cols].mean().round(1)
print(perfil)

fig, ax = plt.subplots(figsize=(8,4))
sns.heatmap(perfil.T, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax)
ax.set_title("perfil medio dos clusters em kmeans")
plt.tight_layout()
plt.savefig("cluster_perfil.png", dpi=150)
plt.show()