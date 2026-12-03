"""
scripts/exploratorio/testar_fala_adulta_nova.py

Pergunta: a célula "fala × maior" do dataset depende de uma fonte só
(C-ORAL-BRASIL), e o leave-one-source-out do C-ORAL fica perto de 0,15. Se
entrarem outras fontes de fala adulta espontânea, o modelo passa a
reconhecer adulto falando em uma fonte que não viu?

Fontes novas (coletores engatilhados, não fazem parte do dataset):
  - SP2010 (src/collection/collect_coraa_adultos.py): entrevistas, São Paulo, 2012–2013, adultos;
  - MuPe (src/collection/collect_mupe.py): histórias de vida, 2007–2010,
    idade exata; 287 adultos e 2 adolescentes (16 e 17 anos);
  - NURC-Recife (collect_coraa_adultos.py): norma culta, adultos, gravações antigas.

Preparação das fontes novas (em memória, sem alterar nada em data/):
  - mesma normalização do text_model (src/modeling/tokenize_for_model.py:
    sem pontuação e marcas de risada) e filtro de 3 a 100 palavras
    (aproximação por contagem de palavras; o pipeline usa o spaCy);
  - divisão treino/validação por group_id (85/15, seed 42), sem vazamento;
  - teto de TETO_TREINO textos por fonte no treino (as fontes novas têm
    dezenas a centenas de milhares de segmentos e dominariam a classe
    "maior"); os segmentos dos 2 adolescentes do MuPe entram inteiros;
  - para manter 50/50, adultos do B2W são cortados na mesma quantidade
    (amostragem aleatória, seed 42), como no teste do Essay-BR.

Variantes: atual; + SP2010 + MuPe; + SP2010 + MuPe + NURC-Recife.
Mede o leave-one-source-out de TODAS as fontes (o conjunto é balanceado uma
vez e o LOSO roda sobre ele, como no dataset atual) e o F1 na validação.

Uso:
    python scripts/exploratorio/testar_fala_adulta_nova.py

Lê: data/final/textage_pt_{train,val}.csv, data/processed/{sp2010,mupe,nurc_recife}.csv
Gera: outputs/results/fala_adulta_nova/fala_adulta_nova.{txt,csv}
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.avaliacao import (  # noqa: E402
    ALGORITMOS, ORIGINAIS, SEED, TETO_TREINO, load_config, preparar_nova,
)

NOVAS = {"sp2010": "SP2010", "mupe": "MuPe", "nurc_recife": "NURC-Recife"}
VARIANTES = {
    "atual": [],
    "+SP2010+MuPe": ["SP2010", "MuPe"],
    "+SP2010+MuPe+NURC": ["SP2010", "MuPe", "NURC-Recife"],
}
OUT_DIR = Path("outputs/results/fala_adulta_nova")


def balancear_cortando_b2w(tr: pd.DataFrame) -> pd.DataFrame:
    excesso = int((~tr["underage"]).sum() - tr["underage"].sum())
    if excesso <= 0:
        return tr
    b2w_adulto = tr[(tr["source"] == "B2W-Reviews") & (~tr["underage"])]
    return tr.drop(index=b2w_adulto.sample(n=min(excesso, len(b2w_adulto)), random_state=SEED).index)


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]
    cols = ["text_model", "underage", "source"]
    train = pd.read_csv("data/final/textage_pt_train.csv", usecols=cols, low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", usecols=cols, low_memory=False)

    novas_tr, novas_va = {}, {}
    for arq, nome in NOVAS.items():
        tr, va = preparar_nova(arq, nome)
        novas_tr[nome], novas_va[nome] = tr[cols], va[cols]
        print(f"  {nome}: treino {len(tr):,} ({int(tr['underage'].sum())} menores) | validação {len(va):,}", flush=True)
    val_todas = pd.concat([val] + list(novas_va.values()), ignore_index=True)

    linhas, composicao = [], {}
    for variante, extras in VARIANTES.items():
        base = pd.concat([train] + [novas_tr[n] for n in extras], ignore_index=True)
        base = balancear_cortando_b2w(base)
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
            print(f"  [{variante:18s}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)", flush=True)
        for nome, r in res.items():
            r["loso_media_originais"] = float(np.mean([r[f"loso_{f}"] for f in ORIGINAIS]))
            linhas.append({"variante": variante, "algoritmo": nome, **r})

    df = pd.DataFrame(linhas)
    lead = ["variante", "algoritmo", "f1_val", "loso_media_originais"]
    df = df[lead + [c for c in df.columns if c.startswith("loso_") and c != "loso_media_originais"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "fala_adulta_nova.csv", index=False)
    rel = ["Fala adulta nova (SP2010, MuPe, NURC-Recife): LOSO de todas as fontes",
           f"TF-IDF max_features={max_features:,}, ngram_range={ngram_range}; teto de {TETO_TREINO:,} textos "
           "por fonte nova no treino; 50/50 cortando adultos do B2W", ""]
    for v, c in composicao.items():
        rel += [f"--- treino '{v}' (colunas: underage False/True) ---", c.to_string(), ""]
    rel += ["f1_val = F1 macro na validação das fontes da variante; loso_media_originais = média nas 6 fontes originais", ""]
    for v in VARIANTES:
        rel += [f"=== {v} ===", df[df["variante"] == v].drop(columns="variante").dropna(axis=1, how="all")
                .to_string(index=False, float_format="%.3f"), ""]
    (OUT_DIR / "fala_adulta_nova.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/fala_adulta_nova.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
