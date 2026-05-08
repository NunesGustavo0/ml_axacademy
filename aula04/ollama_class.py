import pandas as pd
import ollama

MODELO = "llama3.1:8b"

def chamar_ollama(prompt, system=None):
    if system:
        msgs = [{"role":"system", "content":system}]
    else:
        msgs = []

    msgs.append({"role": "user", "content":prompt})
    return ollama.chat(modelo=MODELO, message=msgs)["message"]["content"].strip()

def sentimento_ollama(texto):
    out = chamar_ollama(
        f"classifique o sentimento entre POSITIVO, NEUTRO ou NEGATIVO."
        f"responda com UMA PALAVRA. texto:{texto}").upper()
    if "POSITIVO" in out:
        return "positivo"
    elif "NEGATIVO" in out:
        return "negativo"
    else:
        return "neutro"
    
df = pd.read_csv("dados_com_sentimento.csv")
amostras = pd.concat(
    [df[df["sentimento"] == c].sample(min(7, len))]
)