"""
scripts/exploratorio/testar_olimpiada.py

Pergunta: a célula "escrita × menor" do dataset é dominada pelo Essay-BR
(rótulo presumido), e o leave-one-source-out do Essay-BR fica perto de
zero. Se entrar outra fonte de escrita de menores com série conhecida (a
Olimpíada de Língua Portuguesa, src/collection/collect_olimpiada.py), o
modelo passa a reconhecer escrita de menores em uma fonte que não viu? E
combinada com as fontes novas de fala adulta (scripts/exploratorio/testar_fala_adulta_nova.py)?

Preparação das fontes novas: igual a testar_fala_adulta_nova.py
(normalização do text_model, 3 a 100 palavras, divisão 85/15 por grupo,
teto de adultos por fonte). Todos os textos da Olimpíada são de menores e
entram inteiros.

Balanceamento 50/50, uma vez, antes do LOSO:
  - classe "maior" em excesso: corta adultos do B2W (seed 42);
  - classe "menor" em excesso: corta textos do Essay-BR (seed 42), ou
    seja, troca parte do rótulo presumido por textos com série conhecida.

Variantes: atual; +Olimpíada; +Olimpíada + SP2010 + MuPe + NURC-Recife.
Teste exploratório: nada em data/ é alterado.

Uso:
    python scripts/exploratorio/testar_olimpiada.py

Lê: data/final/textage_pt_{train,val}.csv, data/processed/{olimpiada,sp2010,mupe,nurc_recife}.csv
Gera: outputs/results/olimpiada/olimpiada.{txt,csv}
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

NOVAS = {"olimpiada": "Olimpíada", "sp2010": "SP2010", "mupe": "MuPe", "nurc_recife": "NURC-Recife"}
VARIANTES = {
    "atual": [],
    "+Olimpiada": ["Olimpíada"],
    "+Olimpiada+fala_adulta": ["Olimpíada", "SP2010", "MuPe", "NURC-Recife"],
}
OUT_DIR = Path("outputs/results/olimpiada")


def balancear(tr: pd.DataFrame) -> pd.DataFrame:
    excesso = int((~tr["underage"]).sum() - tr["underage"].sum())
    if excesso > 0:
        alvo = tr[(tr["source"] == "B2W-Reviews") & (~tr["underage"])]
    elif excesso < 0:
        alvo = tr[tr["source"] == "Essay-BR"]
    else:
        return tr
    return tr.drop(index=alvo.sample(n=min(abs(excesso), len(alvo)), random_state=SEED).index)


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
            print(f"  [{variante:24s}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)", flush=True)
        for nome, r in res.items():
            r["loso_media_originais"] = float(np.mean([r[f"loso_{f}"] for f in ORIGINAIS]))
            linhas.append({"variante": variante, "algoritmo": nome, **r})

    df = pd.DataFrame(linhas)
    lead = ["variante", "algoritmo", "f1_val", "loso_media_originais"]
    df = df[lead + [c for c in df.columns if c.startswith("loso_") and c != "loso_media_originais"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "olimpiada.csv", index=False)
    rel = ["Olimpíada de Língua Portuguesa (escrita de menores, série conhecida): LOSO de todas as fontes",
           f"TF-IDF max_features={max_features:,}, ngram_range={ngram_range}; 50/50 cortando adultos do B2W "
           "(excesso de maiores) ou Essay-BR (excesso de menores)", ""]
    for v, c in composicao.items():
        rel += [f"--- treino '{v}' (colunas: underage False/True) ---", c.to_string(), ""]
    rel += ["f1_val = F1 macro na validação das fontes da variante; loso_media_originais = média nas 6 fontes originais", ""]
    for v in VARIANTES:
        rel += [f"=== {v} ===", df[df["variante"] == v].drop(columns="variante").dropna(axis=1, how="all")
                .to_string(index=False, float_format="%.3f"), ""]
    (OUT_DIR / "olimpiada.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/olimpiada.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
