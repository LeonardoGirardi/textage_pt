"""
src/tetos.py

Tetos por fonte × classe e avaliação das configurações. O código estava em
scripts/artigo/testar_tetos.py, de onde scripts/exploratorio/testar_sem_essay_ptpt.py e
scripts/exploratorio/experimento_modalidade_escrita.py o importavam; foi movido para cá,
sem nenhuma mudança de comportamento, para que os scripts de scripts/artigo/
e de scripts/exploratorio/ possam compartilhá-lo.

  SEED, ALGORITMOS, MAIOR_NIVELAVEL   configuração dos testes de tetos
  nivel_agua                          teto único que iguala um total
  configuracoes                       as configurações de tetos comparadas
  aplicar                             aplica os tetos dentro de cada partição
  PART, P                             partição e prefixo das métricas "todas as
                                      fontes no treino" (lidos por avaliar)
  avaliar                             F1, acerto por fonte e LOSO de uma configuração

PART e P são globais DESTE módulo de propósito: avaliar() as lê, e
scripts/artigo/testar_tetos.py (--particao) e
scripts/exploratorio/testar_sem_essay_ptpt.py as reescrevem aqui antes de
chamar avaliar(), como já faziam quando tudo morava no script. O mesmo vale
para ALGORITMOS, que o testar_sem_essay_ptpt.py troca para a variante com pesos.

Quem usa:
  scripts/artigo/testar_tetos.py                       (Tabela 8 do artigo)
  scripts/exploratorio/testar_sem_essay_ptpt.py
  scripts/exploratorio/experimento_modalidade_escrita.py (ALGORITMOS)
"""

import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.fontes import TODAS_FONTES

SEED = 42
ALGORITMOS = {
    "Naive Bayes": lambda: MultinomialNB(),
    "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
    "SVM linear": lambda: LinearSVC(random_state=SEED),
}
MAIOR_NIVELAVEL = ["B2W-Reviews", "C-ORAL-BRASIL", "PEUL-1980", "SP2010"]


def nivel_agua(ns: dict, alvo: int) -> float:
    """Teto único c tal que sum(min(n, c)) = alvo (o maior teto possível que ainda iguala o total)."""
    lo, hi = 0.0, float(max(ns.values()))
    for _ in range(60):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if sum(min(n, c) for n in ns.values()) < alvo else (lo, c)
    return hi


def configuracoes(n: pd.Series) -> dict:
    """n = linhas por (fonte, underage) no dataset sem tetos. Devolve {config: {(fonte, underage): teto}}."""
    v2 = {("Essay-BR", True): 10_000, ("B2W-Reviews", False): 30_000, ("C-ORAL-BRASIL", False): 13_000,
          ("PEUL-1980", False): 9_000, ("SP2010", False): 9_000}
    cfgs = {"A_v2_atual": v2, "E_sem_tetos": {}}
    for nome, essay in [("B_maior_nivelado", 10_000), ("C_nivelado_essay20", 20_000), ("D_nivelado_essay5", 5_000)]:
        menor = sum(min(v, essay) if f == "Essay-BR" else v for (f, u), v in n.items() if u)
        fixos = sum(v for (f, u), v in n.items() if not u and f not in MAIOR_NIVELAVEL)
        c = nivel_agua({f: n[(f, False)] for f in MAIOR_NIVELAVEL}, menor - fixos)
        cfgs[nome] = {("Essay-BR", True): essay} | {(f, False): int(c) for f in MAIOR_NIVELAVEL}
    return dict(sorted(cfgs.items()))


def aplicar(df: pd.DataFrame, tetos: dict, seed: int = SEED) -> pd.DataFrame:
    """Aplica cada teto dentro de cada partição, na mesma fração (split preservado)."""
    manter = pd.Series(True, index=df.index)
    for (fonte, menor), teto in tetos.items():
        mask = (df["source"] == fonte) & (df["underage"] == menor)
        n = int(mask.sum())
        if n <= teto:
            continue
        for split in ("train", "val", "test"):
            idx = df.index[mask & (df["split"] == split)]
            k = len(idx) - round(len(idx) * teto / n)
            manter.loc[pd.Series(idx).sample(n=k, random_state=seed).values] = False
    return df[manter]


PART = "test"  # partição das métricas com todas as fontes no treino ("test" ou "val"); ver --particao
P = "teste"     # prefixo das colunas dessas métricas


def avaliar(df: pd.DataFrame, cfg_modelo: dict, t0: float, nome: str) -> dict:
    ngram, maxf = tuple(cfg_modelo["ngram_range"]), cfg_modelo["max_features"]
    tr, va = (df[df["split"] == s] for s in ("train", "val"))
    te = df[df["split"] == PART]
    fontes = [f for f in TODAS_FONTES if f in set(df["source"])]
    res = {a: {} for a in ALGORITMOS}
    for rodada, tr_r in [("todas", tr)] + [(f, tr[tr["source"] != f]) for f in fontes]:
        vec = TfidfVectorizer(max_features=maxf, ngram_range=ngram)
        X = vec.fit_transform(tr_r["text_model"])
        y = tr_r["underage"].astype(int)
        for a, fab in ALGORITMOS.items():
            m = fab().fit(X, y)
            if rodada == "todas":
                pred = m.predict(vec.transform(te["text_model"]))
                certo = pred == te["underage"].astype(int).to_numpy()
                res[a][f"f1_{P}"] = f1_score(te["underage"].astype(int), pred, average="macro")
                for f in fontes:
                    res[a][f"{P}_{f}"] = float(certo[(te["source"] == f).to_numpy()].mean())
            else:
                va_f = va[va["source"] == rodada]
                pred = m.predict(vec.transform(va_f["text_model"]))
                res[a][f"loso_{rodada}"] = float((pred == va_f["underage"].astype(int).to_numpy()).mean())
        print(f"  [{nome:18s}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(res).T
    out[f"acerto_medio_fontes_{P}"] = out[[f"{P}_{f}" for f in fontes]].mean(axis=1)
    out["loso_media_9"] = out[[f"loso_{f}" for f in fontes]].mean(axis=1)
    return out
