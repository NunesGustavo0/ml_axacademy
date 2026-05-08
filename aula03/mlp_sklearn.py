import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler, LabelEncoder, OneHotEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
)
from sklearn.neural_network import MLPClassifier

sns.set_theme(style="whitegrid", palette="Set2")

df = pd.read_csv("dados_completos.csv")

le_status = LabelEncoder()
df["status_cod"] = le_status.fit_transform(df["status"])
y = df["status_cod"]
classes = le_status.classes_
print(f"Classes: {list(classes)}")

num_cols = ["idade", "tempo_atendimento_min", "score_risco"]
cat_cols = ["prioridade", "canal", "solicitante"]

preprocessador = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols)
])

X = preprocessador.fit_transform(df[num_cols + cat_cols])
print(f"matriz de features: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Treino: {X_train.shape[0]}, Teste: {X_test.shape[0]}")

# Criando modelo
mlp_sk = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.2,
    random_state=42,
    verbose=True,
)

# treinamento modelo
mlp_sk.fit(X_train, y_train)

# Predição modelo
y_pred_sk = mlp_sk.predict(X_test)
print(classification_report(y_test, y_pred_sk, target_names=classes))

fig, ax = plt.subplots(figsize=(7,6))
cm = confusion_matrix(y_test, y_pred_sk)
ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Reds", colorbar=False)
ax.set_title("Matrix de confusão")
plt.tight_layout()
plt.savefig("sklearn_cm.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8,4))
ax.plot(mlp_sk.loss_curve_, label="Treino")
if mlp_sk.validation_scores_:
    ax.plot(mlp_sk.validation_scores_, label="Acuracia")
ax.set_xlabel("Epocas")
ax.set_ylabel("Loss/Perda")
ax.set_title("Curva de Aprendizado")
ax.legend()
plt.tight_layout()
plt.savefig("mlp_sklearn_loss.png", dpi=150)
plt.show()