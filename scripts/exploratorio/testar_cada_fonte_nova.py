"""
scripts/exploratorio/testar_cada_fonte_nova.py

Pergunta: o que CADA fonte candidata traz de ganho e de perda, sozinha? Os
testes anteriores (testar_fala_adulta_nova.py, testar_olimpiada*.py)
adicionam fontes em grupo; aqui cada uma entra isolada no treino atual, e
o efeito é medido por fonte original (diferença para o treino atual).

Fontes candidatas (coletores engatilhados, fora do dataset oficial):
  - Olimpíada (escrita, menores; só Poema, Memórias e Crônica, 5º EF–1º EM);
  - SP2010 (fala, adultos);
  - MuPe (fala, adultos + 2 adolescentes de 16 e 17 anos);
  - NURC-Recife (fala, adultos);
  - PEUL/Censo 1980 (fala, 1980–1982: 14 crianças de 7 a 14 anos, 3 adolescentes
    de 15 a 17 e 28 adultos; src/collection/collect_peul_censo1980.py).

Preparação: igual a testar_fala_adulta_nova.py (normalização do text_model,
3 a 100 palavras, divisão 85/15 por grupo, teto de 5.000 adultos por fonte
nova no treino; menores entram inteiros). Balanceamento 50/50 uma vez, antes
do LOSO: excesso de maiores cortado dos adultos do B2W, excesso de menores
cortado do Essay-BR (seed 42).

Variantes: atual; atual + cada fonte sozinha; atual + todas.
Métricas: F1 macro na validação das fontes da variante e acurácia no
leave-one-source-out de cada fonte. Teste exploratório: nada em data/ muda.

Uso:
    python scripts/exploratorio/testar_cada_fonte_nova.py

Lê: data/final/textage_pt_{train,val}.csv,
    data/processed/{olimpiada,sp2010,mupe,nurc_recife,peul_censo1980}.csv
Gera: outputs/results/cada_fonte_nova/cada_fonte_nova.{txt,csv}
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.avaliacao import ALGORITMOS, ORIGINAIS, SEED, load_config, preparar_nova  # noqa: E402

NOVAS = {"olimpiada": "Olimpíada", "sp2010": "SP2010", "mupe": "MuPe", "nurc_recife": "NURC-Recife",
         "peul_censo1980": "PEUL-1980"}
CATEGORIAS_OLIMPIADA = ["poema", "memorias", "cronica"]
VARIANTES = {"atual": []} | {f"+{n}": [n] for n in NOVAS.values()} | {"+todas": list(NOVAS.values())}
OUT_DIR = Path("outputs/results/cada_fonte_nova")


def balancear(tr: pd.DataFrame) -> pd.DataFrame:
    excesso = int((~tr["underage"]).sum() - tr["underage"].sum())
    if excesso > 0:
        alvo = tr[(tr["source"] == "B2W-Reviews") & (~tr["underage"])]
    elif excesso < 0:
        alvo = tr[tr["source"] == "Essay-BR"]
    else:
        return tr
    return tr.drop(index=alvo.sample(n=min(abs(excesso), len(alvo)), random_state=SEED).index)


def main(variantes: dict = VARIANTES, nome_saida: str = "cada_fonte_nova", titulo: str = "Cada fonte nova sozinha no treino atual"):
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]
    cols = ["text_model", "underage", "source"]
    train = pd.read_csv("data/final/textage_pt_train.csv", usecols=cols, low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", usecols=cols, low_memory=False)

    novas_tr, novas_va = {}, {}
    for arq, nome in NOVAS.items():
        tr, va = preparar_nova(arq, nome)
        if nome == "Olimpíada":
            tr, va = (x[x["categoria"].isin(CATEGORIAS_OLIMPIADA)] for x in (tr, va))
        novas_tr[nome], novas_va[nome] = tr[cols], va[cols]
        print(f"  {nome}: treino {len(tr):,} ({int(tr['underage'].sum())} menores) | validação {len(va):,}", flush=True)
    val_todas = pd.concat([val] + list(novas_va.values()), ignore_index=True)

    linhas, composicao = [], {}
    for variante, extras in variantes.items():
        base = balancear(pd.concat([train] + [novas_tr[n] for n in extras], ignore_index=True))
        composicao[variante] = base.groupby(["source", "underage"]).size().unstack(fill_value=0)
        fontes = ORIGINAIS + extras
        va_var = val_todas[val_todas["source"].isin(fontes)]
        rodadas = [("todas", base, va_var)] + [(f, base[base["source"] != f], va_var[va_var["source"] == f]) for f in fontes]
        res = {a: {} for a in ALGORITMOS}
        for rodada, tr, va in rodadas:
            vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
            X_tr = vec.fit_transform(tr["text_model"].astype(str))
            X_va = vec.transform(va["text_model"].astype(str))
            y_tr, y_va = tr["underage"].astype(int), va["underage"].astype(int).to_numpy()
            for nome, fabrica in ALGORITMOS.items():
                pred = fabrica().fit(X_tr, y_tr).predict(X_va)
                if rodada == "todas":
                    res[nome]["f1_val"] = f1_score(y_va, pred, average="macro")
                else:
                    res[nome][f"loso_{rodada}"] = float((pred == y_va).mean())
            print(f"  [{variante:14s}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)", flush=True)
        for nome, r in res.items():
            r["loso_media_originais"] = float(np.mean([r[f"loso_{f}"] for f in ORIGINAIS]))
            linhas.append({"variante": variante, "algoritmo": nome, **r})

    df = pd.DataFrame(linhas)
    lead = ["variante", "algoritmo", "f1_val", "loso_media_originais"]
    df = df[lead + [c for c in df.columns if c.startswith("loso_") and c != "loso_media_originais"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"{nome_saida}.csv", index=False)

    # diferença para o treino atual, nas colunas das 6 fontes originais
    base_cols = ["f1_val", "loso_media_originais"] + [f"loso_{f}" for f in ORIGINAIS]
    ref = df[df["variante"] == "atual"].set_index("algoritmo")[base_cols]
    delta = df.set_index(["variante", "algoritmo"])[base_cols] - ref
    delta_svm = delta.xs("SVM linear", level="algoritmo").drop(index="atual")
    delta_media = delta.groupby(level="variante").mean().drop(index="atual").loc[delta_svm.index]

    rel = [f"{titulo}: leave-one-source-out de todas as fontes",
           f"TF-IDF max_features={max_features:,}, ngram_range={ngram_range}; teto de 5.000 adultos por fonte nova; "
           "50/50 cortando adultos do B2W (excesso de maiores) ou Essay-BR (excesso de menores)",
           "Olimpíada só com Poema, Memórias e Crônica", ""]
    for v, c in composicao.items():
        rel += [f"--- treino '{v}' (colunas: underage False/True) ---", c.to_string(), ""]
    rel += ["f1_val = F1 macro na validação das fontes da variante; loso_<fonte> = acurácia na fonte fora do treino; "
            "loso_media_originais = média nas 6 fontes originais", ""]
    for v in variantes:
        rel += [f"=== {v} ===", df[df["variante"] == v].drop(columns="variante").dropna(axis=1, how="all")
                .to_string(index=False, float_format="%.3f"), ""]
    rel += ["=== diferença para 'atual' (SVM linear) ===", delta_svm.to_string(float_format="%+.3f"), "",
            "=== diferença para 'atual' (média dos 4 algoritmos) ===", delta_media.to_string(float_format="%+.3f"), ""]
    (OUT_DIR / f"{nome_saida}.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/{nome_saida}.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
