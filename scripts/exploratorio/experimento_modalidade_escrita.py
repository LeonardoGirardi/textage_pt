"""
scripts/exploratorio/experimento_modalidade_escrita.py

Pergunta (hipótese fala × escrita): o B2W é a única fonte de escrita adulta.
Quando ele sai do treino, toda a escrita que sobra é de menores (Redações e
Olimpíada); quando a Olimpíada sai, a escrita que sobra é quase toda do B2W
(adultos). O acerto dessas fontes no leave-one-source-out pode estar medindo
sobretudo para que classe a modalidade escrita aponta no treino, e não a
idade.

Condições (TF-IDF do config + NB, RL e SVM; treino no split de treino,
avaliação na validação de cada fonte só escrita):
  1. LOSO: treino com todas as fontes menos a avaliada (o protocolo geral);
  2. sem escrita exclusiva: um único treino sem as três fontes só escritas
     (B2W, Redações, Olimpíada), isto é, só fala e o D&G (que tem fala e
     escrita nas duas classes). A modalidade escrita deixa de indicar uma
     classe;
  3. controle de tamanho: a condição 1 subamostrada até o tamanho de treino
     da condição 2 (a condição 2 treina com menos dados).

Para cada fonte: acerto e % prevista como menor. Se a hipótese vale, sem
escrita exclusiva no treino o B2W deixa de ir para "menor" e a Olimpíada
deixa de ir para "maior".

Uso:
    python scripts/exploratorio/experimento_modalidade_escrita.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/modalidade/modalidade_escrita.{txt,csv}
"""

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.avaliacao import load_config  # noqa: E402
from src.tetos import ALGORITMOS  # noqa: E402  (NB, RL e SVM)

ESCRITAS = ["B2W-Reviews", "Redações do 5º ano", "Olimpíada"]
OUT_DIR = Path("outputs/results/modalidade")
SEED = 42


def treinar_avaliar(tr: pd.DataFrame, va: pd.DataFrame, cfg: dict, condicao: str) -> list:
    vec = TfidfVectorizer(max_features=cfg["max_features"], ngram_range=tuple(cfg["ngram_range"]))
    X = vec.fit_transform(tr["text_model"].astype(str))
    linhas = []
    for nome, fabrica in ALGORITMOS.items():
        m = fabrica().fit(X, tr["underage"].astype(int))
        for fonte in [f for f in ESCRITAS if f in set(va["source"])]:
            va_f = va[va["source"] == fonte]
            pred = m.predict(vec.transform(va_f["text_model"].astype(str)))
            linhas.append({"condicao": condicao, "algoritmo": nome, "fonte": fonte, "n_treino": len(tr),
                           "acerto": float((pred == va_f["underage"].astype(int).to_numpy()).mean()),
                           "pct_previsto_menor": float(pred.mean()), "pct_menor_real": float(va_f["underage"].mean())})
    return linhas


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    cols = ["text_model", "underage", "source"]
    tr, va = (pd.read_csv(f"data/final/textage_pt_{s}.csv", usecols=cols, low_memory=False) for s in ("train", "val"))

    sem_escrita = tr[~tr["source"].isin(ESCRITAS)]
    linhas = treinar_avaliar(sem_escrita, va, cfg, "sem_escrita_exclusiva")
    print(f"  sem escrita exclusiva ok ({time.perf_counter() - t0:.0f}s)", flush=True)
    for fonte in ESCRITAS:
        tr_loso = tr[tr["source"] != fonte]
        va_f = va[va["source"] == fonte]
        linhas += treinar_avaliar(tr_loso, va_f, cfg, "loso")
        linhas += treinar_avaliar(tr_loso.sample(n=len(sem_escrita), random_state=SEED), va_f, cfg, "loso_mesmo_tamanho")
        print(f"  LOSO {fonte} ok ({time.perf_counter() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(linhas)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "modalidade_escrita.csv", index=False)

    ordem = ["loso", "loso_mesmo_tamanho", "sem_escrita_exclusiva"]
    tab = lambda col: df.pivot_table(index=["fonte", "algoritmo"], columns="condicao", values=col)[ordem]
    media = df.groupby(["fonte", "condicao"])[["acerto", "pct_previsto_menor"]].mean().unstack()
    n = df.groupby("condicao")["n_treino"].agg(["min", "max"])
    rel = ["Hipótese fala × escrita: fontes só escritas avaliadas com e sem escrita exclusiva no treino "
           "(validação; TF-IDF + NB, RL e SVM)", "",
           "loso = treino sem a fonte avaliada; loso_mesmo_tamanho = idem, subamostrado ao tamanho da condição "
           "sem escrita; sem_escrita_exclusiva = treino só com fala e D&G (sem B2W, Redações e Olimpíada)", "",
           "--- tamanho do treino ---", n.to_string(), "",
           "=== média dos 3 algoritmos ===", media.to_string(float_format="%.3f"), "",
           "=== acerto ===", tab("acerto").to_string(float_format="%.3f"), "",
           "=== % prevista como menor ===", tab("pct_previsto_menor").to_string(float_format="%.3f"), ""]
    (OUT_DIR / "modalidade_escrita.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/modalidade_escrita.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
