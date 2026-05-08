import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

df = pd.read_csv("dados_completos.csv")

POS = ["aprovado", "completa", "excelente", "satisfeito",
        "perfeito", "agil", "tranquilo", "limpo"]
NEG = ["irritado", "reclamacao", "ilegiveis", "suspeito",
        "pessimo", "frustada", "fraude", "ruim"]

def rotular(texto):
    t = str(texto).lower()
    if any(p in t for p in POS): return "positivo"
    if any(p in t for p in NEG): return "negativo"
    return "neutro"

df["sentimento"] = df["observacao"].apply(rotular)
print(df["sentimento"].value_counts())

textos = df["observacao"].fillna("")
y = df["sentimento"]

# Treino de modelos
X_train, X_teste, y_train, y_test = train_test_split(textos, y, test_size=0.2, random_state=42, stratify=y)

# Selecionar o modelo de ML - 1) FT-IDF + SVM
pipe_svc = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=500, ngram_range=(1, 2))),
    ("svc", LinearSVC(random_state=42, max_iter=50)),
])

pipe_svc.fit(X_train, y_train)
print(classification_report(y_test, pipe_svc.predict(X_teste)))