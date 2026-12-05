"""Interface local para testar o recuperador no navegador."""
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

from recuperador import carregar_trechos, recuperar

HOST = "127.0.0.1"
PORT = 8765


def pagina(pergunta, rankings):
    secoes = []
    for titulo, itens in rankings.items():
        resultados = "".join(
            f"<li><strong>{escape(trecho.id)}</strong> · {escape(trecho.fonte)} · "
            f"{score:.4f}<p>{escape(trecho.texto)}</p></li>"
            for trecho, score in itens
        )
        nome = "Busca semântica" if titulo == "semantico" else "Busca lexical"
        secoes.append(f"<section><h2>{nome}</h2><ol>{resultados}</ol></section>")
    return f"""<!doctype html>
<html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Busca nos manuais</title>
<style>
*{{box-sizing:border-box}}body{{font:16px system-ui;background:#eef3f5;color:#142c3b;margin:0}}
main{{max-width:1100px;margin:auto;padding:32px 22px}}h1{{margin-top:0}}
form{{display:flex;gap:10px;flex-wrap:wrap}}label{{width:100%;font-weight:650}}
input{{flex:1;min-width:220px;padding:12px;border:1px solid #8298a4;border-radius:8px;font:inherit}}
button{{background:#145269;color:white;padding:12px 20px;border:0;border-radius:8px;font:inherit;cursor:pointer}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}}
section{{background:white;border-radius:12px;padding:0 18px}}li{{margin:0 0 16px}}li p{{margin:5px 0}}small{{display:block;margin:18px 0}}
</style>
<main><h1>Busca nos manuais</h1>
<form><label for="q">Pergunta</label><input id="q" name="q" value="{escape(pergunta, quote=True)}"
placeholder="Ex.: Qual é o identificador exato do CNC?" maxlength="500" required autofocus>
<button>Buscar</button></form>
<small>Acervo fictício. Confira se os trechos sustentam a resposta.</small>
<div class="grid">{"".join(secoes)}</div></main></html>"""


class Interface(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path != "/":
            self.send_error(404)
            return
        pergunta = parse_qs(url.query).get("q", [""])[0].strip()
        if len(pergunta) > 500:
            self.send_error(400, "Pergunta excede 500 caracteres.")
            return
        rankings = next(recuperar(self.server.trechos, [pergunta], offline=True)) if pergunta else {}
        dados = pagina(pergunta, rankings).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)


if __name__ == "__main__":
    with HTTPServer((HOST, PORT), Interface) as servidor:
        servidor.trechos = carregar_trechos()
        print(f"Servidor disponível em http://{HOST}:{PORT}", flush=True)
        servidor.serve_forever()
