import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="Set2")

df = pd.read_csv("dados_completos.csv")

print(f"Dimensoes: {df.shape[0]} linhas x {df.shape[1]} colunas")
print(df.info())
print(df.describe())

print(df["status"].value_counts())
print(df["status"].value_counts(normalize=True).mul(100).round(1))

# plotar a distribuição de status
fig, ax = plt.subplots(figsize=(8,4))
ordem = ['ATIVO', 'PENDENTE', 'EM_ANALISE', "REJEITADO", "CANCELADO"]
sns.countplot(data=df, x="status", order=ordem, ax=ax)
ax.set_title("distribuição de status entre cadastros")
ax.set_xlabel("status")
ax.set_ylabel("quantidade")

for p in ax.patches:
    ax.annotate(
        f"{int(p.get_height())}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha = "center", va = "bottom", fontsize=10,
    )

plt.tight_layout()
plt.savefig("eda_status.png", dpi=150)
plt.show()

# Histogramas
fig, axes = plt.subplots(1, 3, figsize=(14,4))

# Idade
sns.histplot(df["idade"], bins=20, kde=True, ax=axes[0])
axes[0].set_title("Distribuicao de idade")

# Tempo de atendimento
sns.histplot(df["tempo_atendimento_min"], bins=30, kde=True, ax=axes[1])
axes[1].set_title("Tempo de atendimento")

# Score
sns.histplot(df["score_risco"], bins=20, kde=True, ax=axes[2])
axes[2].set_title("Score de risco (0-100)")

plt.tight_layout()
plt.savefig("eda_numerica.png", dpi=150)
plt.show()

# Bloxplot entre score vs status
fig, ax = plt.subplots(figsize=(8,4))
sns.boxplot(data=df, x="status", y="score_risco", order=ordem, ax=ax)

ax.set_title("Score de risco por status")
ax.set_xlabel("status")
ax.set_ylabel("score de risco")
plt.tight_layout()
plt.savefig("eda_boxplot.png", dpi=150)
plt.show()