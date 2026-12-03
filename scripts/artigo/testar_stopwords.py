"""
scripts/artigo/testar_stopwords.py

Pedido do orientador: retirar preposições, pontuação e palavras que se
repetem demais (stopwords) antes do TF-IDF. Pontuação já sai em
"text_model" (src/modeling/tokenize_for_model.py); aqui o teste é sobre as
palavras.

Lista de stopwords: união das listas de português do NLTK e do spaCy
(preposições, artigos, pronomes, conjunções, verbos auxiliares etc.) —
remoção agressiva, de propósito.

Quatro variantes do texto de entrada do TF-IDF:
  - original        : como o baseline hoje;
  - sem_stopwords   : remove todas as stopwords da lista;
  - sem_stop_maxdf  : remove as stopwords E, depois, qualquer termo que
                      apareça em mais de MAX_DF dos textos de treino
                      ("palavras que se repetem demais");
  - so_stopwords    : o inverso — mantém SÓ as stopwords (sobra o "estilo",
                      sem o assunto). Mostra quanto do sinal vem de
                      palavras funcionais vs. de conteúdo/tema.

Pra cada variante x algoritmo (os mesmos de scripts/exploratorio/comparar_algoritmos_tfidf.py):
F1 macro na validação (todas as fontes no treino) e leave-one-source-out
(acerto na fonte excluída). Textos que ficam vazios depois do filtro são
mantidos (o modelo vê um vetor zerado) pra não mudar o conjunto de
avaliação — a proporção de vazios é reportada.

Uso:
    python scripts/artigo/testar_stopwords.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_stopwords/stopwords.{txt,csv}
      (gráficos: scripts/exploratorio/gerar_graficos.py -> outputs/plots/stopwords/)
"""

import sys
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from nltk.corpus import stopwords as nltk_stopwords
from spacy.lang.pt.stop_words import STOP_WORDS as SPACY_STOP_WORDS
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42
MAX_DF = 0.05  # termo em mais de 5% dos textos de treino é cortado na variante sem_stop_maxdf
STOPWORDS = {w.lower() for w in nltk_stopwords.words("portuguese")} | {w.lower() for w in SPACY_STOP_WORDS}
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fontes import TODAS_FONTES  # noqa: E402  (lista única de fontes, v0.2.0)
ALGORITMOS = {
    "Naive Bayes": lambda: MultinomialNB(),
    "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
    "SVM linear": lambda: LinearSVC(random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
}
VARIANTES = ["original", "sem_stopwords", "sem_stop_maxdf", "so_stopwords"]
OUT_DIR = Path("outputs/results/tfidf_stopwords")
_TOKEN = re.compile(r"\w+", re.UNICODE)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def filtrar(texto: str, manter_stopwords: bool) -> str:
    toks = _TOKEN.findall(str(texto).lower())
    return " ".join(t for t in toks if (t in STOPWORDS) == manter_stopwords)


def preparar(serie: pd.Series, variante: str) -> pd.Series:
    if variante == "original":
        return serie.astype(str)
    return serie.map(lambda t: filtrar(t, manter_stopwords=(variante == "so_stopwords")))


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]

    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"train: {len(train):,} | val: {len(val):,} | stopwords na lista: {len(STOPWORDS)}")

    linhas, info = [], {}
    for variante in VARIANTES:
        tr_txt, va_txt = preparar(train["text_model"], variante), preparar(val["text_model"], variante)
        n_tok = lambda s: s.str.split().str.len().fillna(0)  # noqa: E731
        info[variante] = {
            "vazios_treino": float((tr_txt.str.strip() == "").mean()),
            "tokens_medios": float(n_tok(tr_txt).mean()),
        }
        kw = {"max_df": MAX_DF} if variante == "sem_stop_maxdf" else {}

        rodadas = [("todas", train.index)] + [(f, train.index[train["source"] != f]) for f in TODAS_FONTES]
        res = {a: {} for a in ALGORITMOS}
        for rodada, idx in rodadas:
            vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, **kw)
            X_tr = vec.fit_transform(tr_txt.loc[idx])
            y_tr = train.loc[idx, "underage"].astype(int)
            mask_va = np.ones(len(val), bool) if rodada == "todas" else (val["source"] == rodada).to_numpy()
            X_va, y_va = vec.transform(va_txt[mask_va]), val.loc[mask_va, "underage"].astype(int).to_numpy()
            if rodada == "todas":
                info[variante]["vocab"] = len(vec.vocabulary_)
            for nome, fabrica in ALGORITMOS.items():
                pred = fabrica().fit(X_tr, y_tr).predict(X_va)
                if rodada == "todas":
                    res[nome]["f1_val"] = f1_score(y_va, pred, average="macro")
                else:
                    res[nome][f"loso_{rodada}"] = float((pred == y_va).mean())
            print(f"  [{variante:15s}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)")

        for nome, r in res.items():
            r["loso_media"] = float(np.mean([r[f"loso_{f}"] for f in TODAS_FONTES]))
            linhas.append({"variante": variante, "algoritmo": nome, **r})

    df = pd.DataFrame(linhas)
    df = df[["variante", "algoritmo", "f1_val", "loso_media"] + [f"loso_{f}" for f in TODAS_FONTES]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "stopwords.csv", index=False)

    rel = [
        "Remoção de stopwords antes do TF-IDF",
        f"Lista: NLTK ∪ spaCy (português) = {len(STOPWORDS)} palavras | max_features={max_features:,}, "
        f"ngram_range={ngram_range} | max_df da variante sem_stop_maxdf = {MAX_DF}",
        f"Exemplos da lista: {', '.join(sorted(STOPWORDS)[:40])} ...",
        "",
        "Efeito no texto (treino):",
    ]
    for v, i in info.items():
        rel.append(f"  {v:15s}: {i['tokens_medios']:.1f} tokens/texto em média | "
                   f"{i['vazios_treino']:.1%} textos vazios | vocabulário {i['vocab']:,}")
    rel += ["", "f1_val = F1 macro (validação, todas as fontes no treino); loso_* = acerto na fonte excluída", ""]
    for v in VARIANTES:
        rel += [f"=== {v} ===", df[df["variante"] == v].drop(columns="variante").to_string(index=False, float_format="%.4f"), ""]
    (OUT_DIR / "stopwords.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/stopwords.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
