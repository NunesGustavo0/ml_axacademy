from sklearn.preprocessing import (StandardScaler, OneHotEncoder)
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
import matplotlib.pyplot as plt
import pandas as pd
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
X_2d = PCA(n_components=2, random_state=42).fit_transform(X)

iso = IsolationForest(
    contamination=0.06, random_state=42
)

df["anomalia_iso"] = iso.fit_predict(X)
df["anomalia_iso"] = df["anomalia_iso"].map({1: "normal", -1: "anomalia"})

print(df["anomalia_iso"].value_counts())

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.06)
pred_lof = lof.fit_predict(X)
df["anomalia_lof"] = pd.Series(pred_lof).map({1: "normal", -1: "anomalia"})
print(df["anomalia_lof"].value_counts())

fig, axes = plt.subplots(1,2, figsize=(16,6))
for ax, col, titulo in [
    (axes[0], "anomalia_iso", "isolationforest"),
    (axes[1], "anomalia_lof", "lof")
]:
    normais = df[col] == "normal"
    ax.scatter(X_2d[normais, 0], X_2d[normais, 1], c="blue", alpha=0.3, label="Normal")
    ax.scatter(X_2d[-normais, 0], X_2d[-normais, 1], c="red", marker="x", s=60, label="Anomalia")
    ax.set_title(titulo)
    ax.legend()
plt.tight_layout()
plt.savefig("anomalias.png", dpi=150)
plt.show()

df.to_csv("dados_anomalias.csv", index=False)