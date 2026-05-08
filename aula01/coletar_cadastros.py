import csv 
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:5000/cadastros/dinamico"
SAIDA = "dados_coletados.csv"

def coletar():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        pagina = browser.new_page()

        print("[1/4] acessando o portal...")

        pagina.goto(URL)

        pagina.wait_for_selector("#tabela-dinamica tbody tr", timeout=10000)
        print("[2/4] aguardando o carregamento dinâmico...")

        linhas = pagina.query_selector_all("#tabela-dinamica tbody tr")
        print("[3/4] extraindo dados da tabela...")

        registros = []

        for linha in linhas:
            celulas = linha.query_selector_all("td")
            registro = {
                "id_solicitacao": celulas[0].inner_text(),
                "nome_completo": celulas[1].inner_text(),
                "cpf": celulas[2].inner_text(),
                "status": celulas[3].inner_text(),
                "prioridade": celulas[4].inner_text(),
                "canal": celulas[5].inner_text()
            }
            registros.append(registro)

        browser.close()
        print(f"[4/4] salvando os dados {len(registros)} no arquivo {SAIDA}...")
        campos = list(registros[0].keys())
        with open(SAIDA, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=campos)
            writer.writeheader()
            writer.writerows(registros)

        print("finalizado")

if __name__ == "__main__":
    coletar()