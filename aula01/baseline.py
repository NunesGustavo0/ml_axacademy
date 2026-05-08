from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import (StandardScaler, LabelEncoder, OneHotEncoder)
from sklearn.compose import Columntransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report, ConfusionMatrixDisplay)
import pandas as pd
import matplotlib.pyplot as plt 

df = pd.read_csv("dados_completos.csv")

num_cols = ["idade", "tempo_atendimento_min", "score_risco"]
cat_cols = ["prioridade", "canal", "solicitante"]

le = LabelEncoder()
y = le.fit_transform(df["status"])

preprocessador = Columntransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols)
])

pipeline = Pipeline([
    ("prep", preprocessador),
    ("rf", RandomForestClassifier(
        n_estimators=100, random_state=23
    ))
])

# Treinar
# Separando dataset
X_train, X_test, y_train, y_test = train_test_split(
    df[num_cols + cat_cols], y, test_size=0.2, random_state=23, stratify=y
)
print("treinando...")

# treinar
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print("REPORTS")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Matriz de confusão
fig, ax = plt.subplots(figsize=(8,6))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=le.classes_,
    cmap="Reds",
    ax=ax
)

ax.set_title("Baseline Random Forest - Matriz de confusão")
plt.tight_layout()
plt.savefig("baseline.png", dpi=150)
plt.show()