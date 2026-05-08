import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (StandardScaler, OneHotEncoder, LabelEncoder)
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay)
# modelo de MLP do keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.utils.class_weight import compute_class_weight

df = pd.read_csv("dados_completos.csv")

# definição do alvo - status (classe)
le_status = LabelEncoder()
df["status_cod"] = le_status.fit_transform(df["status"])
y = df["status_cod"]
classes = le_status.classes_
# print(f"qtde de classes: {len(classes)}")

# definição dos atributos - campos
num_cols = ["idade", "tempo_atendimento_min", "score_risco"]
cat_cols = ["prioridade", "canal", "solicitante"]

preprocessador = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols)
])
X = preprocessador.fit_transform(df[num_cols + cat_cols])
# print(f"atributos: {X.shape[1]} colunas.")

# separar o dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# print(f"Treino: {X_train.shape[0]}, Teste: {X_test.shape[0]}")

# criar o modelo de MLP no keras
tf.random.set_seed(42)
np.random.seed(42)

n_classes = len(classes)

modelo_keras = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(
        128, activation="relu",
        kernel_regularizer=regularizers.l2(1e-4)
    ),
    # batch norm
    layers.BatchNormalization(),
    layers.Dropout(0.3),

    layers.Dense(
        64, activation="relu",
        kernel_regularizer=regularizers.l2(1e-4)
    ),
    # batch norm
    layers.BatchNormalization(),
    layers.Dropout(0.2),

    layers.Dense(
        32, activation="relu",
        kernel_regularizer=regularizers.l2(1e-4)
    ),
    # batch norm
    layers.BatchNormalization(),
    layers.Dropout(0.1),

    layers.Dense(
        n_classes, activation="softmax"
    ),
])

modelo_keras.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

modelo_keras.summary()

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True,
)
'''
historico = modelo_keras.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=1,
)

y_pred_keras = modelo_keras.predict(X_test).argmax(axis=1)
print(classification_report(y_test, y_pred_keras, target_names=classes))

fig, ax = plt.subplots(figsize=(7,6))
cm = confusion_matrix(y_test, y_pred_keras)
ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Reds", colorbar=False)
ax.set_title("Matriz de Confusão")
plt.tight_layout()
plt.savefig("sklearn_cm.png", dpi=150)
plt.show()
'''
# Tentar aplicar a técnica do class-weight (ponderar o uso de amostras de classes)
cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
cw_dict = dict(enumerate(cw))

# Vamos recriar a nossa rede enural com o class weight
historico = modelo_keras.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_split=0.2,
    class_weight=cw_dict,
    callbacks=[early_stop],
    verbose=1,
)

y_pred_keras = modelo_keras.predict(X_test).argmax(axis=1)
print(classification_report(y_test, y_pred_keras, target_names=classes))
loss_test, acc_teste = modelo_keras.evaluate(X_train, y_train, verbose=0)

fig, ax = plt.subplots(figsize=(8,6))
cm = confusion_matrix(y_test, y_pred_keras)
ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Reds", colorbar=False)
ax.set_title("Matriz de Confusão")
plt.tight_layout()
plt.savefig("sklearn_cm2.png", dpi=150)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14,7))
axes[0].plot(historico.history["loss"], label="treino")
axes[0].plot(historico.history["val_loss"], label="validação")
axes[0].set_title("Perda")
axes[0].set_xlabel("Epoca")
axes[0].set_ylabel("loss")
axes[0].legend()

axes[1].plot(historico.history["accuracy"], label="treino")
axes[1].plot(historico.history["val_accuracy"], label="validação")
axes[1].set_title("Acuracia")
axes[1].set_xlabel("Epoca")
axes[1].set_ylabel("acuracia")
axes[1].legend()

plt.tight_layout()
plt.savefig("mlp_keras_curvas.png", dpi=150)
plt.show()