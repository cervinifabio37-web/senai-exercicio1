"""Recuperação e avaliação da situação de aprendizagem v2."""
import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from model2vec import StaticModel

ROOT = Path(__file__).resolve().parent
K = 3
MODEL = "minishlab/potion-multilingual-128M"
REVISION = "73908c3438cf03b6a01bcb9611d62b23d0726f08"



@dataclass(frozen=True)
class Trecho:
    id: str
    fonte: str
    texto: str


def carregar_trechos():
    trechos = []
    for arquivo in sorted((ROOT / "dados").glob("*.txt")):
        partes = re.split(r"(?m)^\[([A-Z]+-\d+)\]\s+", arquivo.read_text(encoding="utf-8-sig"))
        if partes[0].strip() or len(partes) == 1:
            raise ValueError(f"Formato inválido em {arquivo.name}")
        trechos.extend(Trecho(id_, arquivo.name, texto.strip())
                       for id_, texto in zip(partes[1::2], partes[2::2], strict=True))
    if len(trechos) < K or len({t.id for t in trechos}) != len(trechos):
        raise ValueError("Corpus insuficiente ou com IDs duplicados.")
    return trechos


def termos(texto):
    return set(re.findall(r"[^\W_]+(?:-[^\W_]+)*", texto.casefold()))


def normalizar(vetores):
    normas = np.linalg.norm(vetores, axis=1, keepdims=True)
    return np.divide(vetores, normas, out=np.zeros_like(vetores), where=normas != 0)


def ordenar(trechos, scores):
    return sorted(zip(trechos, map(float, scores), strict=True),
                  key=lambda item: (-item[1], item[0].id))[:K]


def recuperar(trechos, perguntas, offline):
    caminho = snapshot_download(MODEL, revision=REVISION, local_files_only=offline,
                                allow_patterns=["config.json", "model.safetensors", "tokenizer.json"])
    modelo = StaticModel.from_pretrained(caminho)
    documentos = normalizar(modelo.encode([trecho.texto for trecho in trechos]))
    consultas = normalizar(modelo.encode(perguntas))
    termos_docs = [termos(trecho.texto) for trecho in trechos]
    for pergunta, scores in zip(perguntas, consultas @ documentos.T, strict=True):
        consulta = termos(pergunta)
        yield {
            "lexical": ordenar(trechos, [len(consulta & doc) for doc in termos_docs]),
            "semantico": ordenar(trechos, scores),
        }


def gravar_csv(caminho, campos, linhas):
    with caminho.open("w", encoding="utf-8-sig", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos, delimiter=";")
        escritor.writeheader()
        escritor.writerows(linhas)


def avaliar(trechos, offline):
    with (ROOT / "referencia.csv").open(encoding="utf-8-sig", newline="") as arquivo:
        referencia = list(csv.DictReader(arquivo))
    pasta = ROOT / "resultados"
    pasta.mkdir(exist_ok=True)
    resultados = {"lexical": [], "semantico": []}
    metricas = []
    perguntas = [linha["pergunta"] for linha in referencia]
    corpus_ids = {trecho.id for trecho in trechos}
    for linha, rankings in zip(referencia, recuperar(trechos, perguntas, offline), strict=True):
        relevantes = set(linha["relevantes"].split()) 
        if not relevantes <= corpus_ids:
            raise ValueError(f"Referência contém IDs desconhecidos em {linha['id']}.")
        for metodo, ranking in rankings.items():
            ids = [trecho.id for trecho, _ in ranking]
            encontrados = relevantes.intersection(ids)
            for posicao, (trecho, score) in enumerate(ranking, 1):
                resultados[metodo].append({
                    "id_pergunta": linha["id"], "pergunta": linha["pergunta"],
                    "categoria": linha["categoria"], "posicao": posicao,
                    "id_trecho": trecho.id, "fonte": trecho.fonte, "score": f"{score:.8f}",
                    "relevante": int(trecho.id in relevantes), "texto": trecho.texto,
                })
            metricas.append({
                "id_pergunta": linha["id"], "categoria": linha["categoria"],
                "metodo": metodo, "ids_retornados": " ".join(ids),
                "ids_irrelevantes": " ".join(id_ for id_ in ids if id_ not in relevantes),
                "ids_omitidos": " ".join(sorted(relevantes - encontrados)),
                "recall_3": len(encontrados) / len(relevantes) if relevantes else "",
                "precisao_3": len(encontrados) / K if relevantes else "",
                "acerto_1": int(ids[0] in relevantes) if relevantes else "",
            })
    for metodo, linhas in resultados.items():
        gravar_csv(pasta / f"{metodo}.csv", list(linhas[0]), linhas)
    gravar_csv(pasta / "avaliacao.csv", list(metricas[0]), metricas)
    for metodo in resultados:
        validas = [m for m in metricas if m["metodo"] == metodo and m["recall_3"] != ""]
        medias = [sum(m[c] for m in validas) / len(validas)
                  for c in ("recall_3", "precisao_3", "acerto_1")]
        print(f"{metodo} ({len(validas)} perguntas com evidência) | "
              f"Recall@3 {medias[0]:.2%} | Precisão@3 {medias[1]:.2%} | Top 1 {medias[2]:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Usa o modelo do cache local.")
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--avaliar", action="store_true")
    modo.add_argument("--pergunta")
    args = parser.parse_args()
    trechos = carregar_trechos()
    if args.avaliar:
        avaliar(trechos, args.offline)
        return
    if not args.pergunta.strip():
        parser.error("Informe uma pergunta com texto.")
    for ranking in recuperar(trechos, [args.pergunta], args.offline):
        for metodo, itens in ranking.items():
            print(f"\n{metodo.upper()}")
            for posicao, (trecho, score) in enumerate(itens, 1):
                print(f"{posicao}. [{trecho.id}] {trecho.fonte} ({score:.4f})\n   {trecho.texto}")
    print("\nResultados são candidatos de um acervo fictício. A suficiência da evidência requer revisão.")


if __name__ == "__main__":
    main()
