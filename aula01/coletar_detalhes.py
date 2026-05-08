import csv 
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:5000"
SAIDA = "dados_completos.csv"
CAMPOS = [
  "canal",
  "cpf",
  "data_solicitacao",
  "email",
  "endereco",
  "id_solicitacao",
  "idade",
  "nascimento",
  "observacao",
  "prioridade",
  "score_risco",
  "solicitante",
  "telefone",
  "tempo_atendimento_min"
]

def extrair_campos(pagina, seletor):
    el = pagina.query_selector(seletor)
    return el.inner_text().strip() if el else ""

def coletar_detalhes():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        pagina = browser.new_page()

        registros = []
        total = 500

        for id_ in range(1, total+1):
            url = f"{URL}/cadastro/{id_}"
            pagina.goto(url)
            pagina.wait_for_selector(".ficha__cabecalho")

            nome = pagina.query_selector(".ficha__cabecalho h1").inner_text()
            status = pagina.query_selector(".ficha__cabecalho .badge").inner_text()

            registro = {"nome_completo": nome, "status": status}

            registro["id_solicitacao"] = extrair_campos(pagina, seletor="#id-sol")
            registro["cpf"] = extrair_campos(pagina, seletor="#cpf")
            registro["telefone"] = extrair_campos(pagina, seletor="#telefone")
            registro["email"] = extrair_campos(pagina, seletor="#email")
            registro["nascimento"] = extrair_campos(pagina, seletor="#nascimento")
            registro["idade"] = extrair_campos(pagina, seletor="#idade")
            registro["endereco"] = extrair_campos(pagina, seletor="#endereco")
            registro["solicitante"] = extrair_campos(pagina, seletor="#solicitante")
            registro["prioridade"] = extrair_campos(pagina, seletor="#prioridade")
            registro["canal"] = extrair_campos(pagina, seletor="#canal")
            registro["data_solicitacao"] = extrair_campos(pagina, seletor="#data")

            # Campos numéricos
            tempo_raw = extrair_campos(pagina, "#tempo")
            registro["tempo_atendimento_min"] = (tempo_raw.replace(" min", ""))
            score_raw = extrair_campos(pagina, "#score")
            registro["score_risco"] = (score_raw.replace(" / 100", ""))

            registro["observacao"] = extrair_campos(pagina, seletor="#observacao")

            registros.append(registro)

            if id_ % 50 == 0:
                print(f"Coletando {id_}/{total}")

        browser.close()
        campos = list(registros[0].keys())
        with open(SAIDA, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=campos)
            writer.writeheader()
            writer.writerows(registros)

        print("finalizado")

    return registros

if __name__ == "__main__":
    coletar_detalhes()