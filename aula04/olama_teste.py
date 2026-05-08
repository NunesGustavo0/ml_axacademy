import sys
import pandas as pd
import ollama

MODEL = "llama3.1:8b"

df = pd.read_csv("dados_completos.csv")

resumo = (
    f"dataset: {df.shape[0]} cadastros, {df.shape[1]} colunas."
    f"status: {df['status'].value_counts().to_dict()}."
    f"prioridade: {df['prioridade'].value_counts().to_dict()}."
    f"canais: {df['canal'].value_counts().to_dict()}."
    f"idade: media={df['idade'].mean()}."
    f"tempo de atendimento: media={df['tempo_atendimento_min'].mean()}."
    f"score de risco: {df['score_risco'].mean()} (0 a 100)."
)

contexto = {
    "voce e um assistente de dataminig especializado no dataset do portal fake"
    f"conhece os dados do dataset {resumo} e deve responder SEM inventar valores."
    "se o usuario pedir algo que nao esta no resumo, diga 'nao tenho essa dedao carregado'"
    "responda em portugues tecnico e consiso (com no maximo 4 linhas)"
}

historico = [{"role":"system", "content":contexto}]

def chat(pergunta):
    historico.append({"role":"system", "content":pergunta})
    resposta = ollama.chat(
        model=MODEL,
        messages=historico,
        options={"temperature":0},
    )
    resposta = resposta["message"]["content"]
    historico.append({"role":"assistant", "content":resposta})
    return resposta

perguntas = [
    "qual a distribuicao de status no dataset?",
    "qual o status mais raro e quantos registros tem?",
    "tem outliers de tempo de atendimento? quantos?",
    "qual a media de score de risco?",
    "o dataset e desbalanceado? em que sentido?"
]

for p in perguntas:
    print(f"Q: {p}")
    print(f"A: {chat(p)}")

print(f"Histórico cresceu para {len(historico)} mensagens... ")