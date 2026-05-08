import requests
from bs4 import BeautifulSoup

resp = requests.get('http://127.0.0.1:5000/cadastros')
soup = BeautifulSoup(resp.text, "html.parser")

linhas = soup.select("#tabela-cadastros tbody tr")
print(f"linhas encontradas: {len(linhas)}")