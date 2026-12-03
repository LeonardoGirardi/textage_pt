"""
scripts/artigo/avaliar_dataset_oficial.py

Avalia uma versão do dataset oficial (splits em data/final/ ou um backup,
ex.: data/final_v1_6fontes/) com o mesmo protocolo, para comparar versões:
  - TF-IDF (max_features e n-gramas do config) + os 4 algoritmos de
    scripts/exploratorio/comparar_algoritmos_tfidf.py;
  - F1 macro na validação e no TESTE (modelo treinado no treino inteiro);
  - acerto por fonte no teste;
  - leave-one-source-out de TODAS as fontes da versão: treina sem a fonte,
    avalia na validação dela.
Usa só o split salvo (não rebalanceia nada), para medir o dataset como ele é.

Uso:
    python scripts/artigo/avaliar_dataset_oficial.py                                   # data/final (v3)
    python scripts/artigo/avaliar_dataset_oficial.py --dados data/final_v2_9fontes --nome v2
    python scripts/artigo/avaliar_dataset_oficial.py --dados data/final_v1_6fontes --nome v1_6fontes

Gera: outputs/results/dataset_oficial/<nome>.{txt,csv}
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.avaliacao import ALGORITMOS, ORIGINAIS, load_config  # noqa: E402

OUT_DIR = Path("outputs/results/dataset_oficial")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default="data/final")
    ap.add_argument("--nome", default="v3")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]
    cols = ["text_model", "underage", "source"]
    tr, va, te = (pd.read_csv(f"{args.dados}/textage_pt_{s}.csv", usecols=cols, low_memory=False)
                  for s in ("train", "val", "test"))
    fontes = sorted(tr["source"].unique(), key=lambda f: (f not in ORIGINAIS, ORIGINAIS.index(f) if f in ORIGINAIS else f))

    res = {a: {} for a in ALGORITMOS}
    rodadas = [("todas", tr)] + [(f, tr[tr["source"] != f]) for f in fontes]
    for rodada, tr_r in rodadas:
        vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        X_tr = vec.fit_transform(tr_r["text_model"].astype(str))
        y_tr = tr_r["underage"].astype(int)
        for nome, fabrica in ALGORITMOS.items():
            modelo = fabrica().fit(X_tr, y_tr)
            if rodada == "todas":
                for split, df in (("val", va), ("test", te)):
                    pred = modelo.predict(vec.transform(df["text_model"].astype(str)))
                    res[nome][f"f1_{split}"] = f1_score(df["underage"].astype(int), pred, average="macro")
                    if split == "test":
                        certo = pred == df["underage"].astype(int).to_numpy()
                        for f in fontes:
                            res[nome][f"teste_{f}"] = float(certo[(df["source"] == f).to_numpy()].mean())
            else:
                va_f = va[va["source"] == rodada]
                pred = modelo.predict(vec.transform(va_f["text_model"].astype(str)))
                res[nome][f"loso_{rodada}"] = float((pred == va_f["underage"].astype(int).to_numpy()).mean())
        print(f"  [{args.nome}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(res).T
    # fontes da v1 presentes na versão (a v3 não tem o Essay-BR: 5 das 6)
    df["loso_media_originais"] = df[[f"loso_{f}" for f in ORIGINAIS if f in fontes]].mean(axis=1)
    df["loso_media_todas"] = df[[f"loso_{f}" for f in fontes]].mean(axis=1)
    lead = ["f1_val", "f1_test", "loso_media_originais", "loso_media_todas"]
    df = df[lead + [f"loso_{f}" for f in fontes] + [f"teste_{f}" for f in fontes]]
    df.index.name = "algoritmo"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"{args.nome}.csv")

    comp = pd.concat({s: d.groupby("source")["underage"].agg(menor="sum", total="size")
                      for s, d in (("train", tr), ("val", va), ("test", te))}, axis=1)
    rel = [f"Avaliação do dataset '{args.nome}' ({args.dados}), split salvo, sem rebalancear",
           f"TF-IDF max_features={max_features:,}, ngram_range={ngram_range}", "",
           "--- composição (menor / total por split) ---", comp.to_string(), "",
           "f1_val / f1_test = F1 macro com o treino inteiro; loso_<fonte> = acerto na validação da fonte quando ela "
           "sai do treino; loso_media_originais = média nas fontes da v1 presentes; teste_<fonte> = acerto por fonte no teste", "",
           "=== resumo ===", df[lead].to_string(float_format="%.3f"), "",
           "=== leave-one-source-out ===", df[[f"loso_{f}" for f in fontes]].to_string(float_format="%.3f"), "",
           "=== acerto por fonte no teste (treino inteiro) ===",
           df[[f"teste_{f}" for f in fontes]].to_string(float_format="%.3f"), ""]
    (OUT_DIR / f"{args.nome}.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/{args.nome}.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
