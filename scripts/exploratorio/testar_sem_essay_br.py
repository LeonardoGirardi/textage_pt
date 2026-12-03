"""
scripts/exploratorio/testar_sem_essay_br.py

Pergunta: o Essay-BR prejudica a generalização do dataset?

Motivo: o rótulo "menor" do Essay-BR é presumido. O corpus (Marinho,
Anchiêta & Moura, 2021/2022) foi coletado por web scraping dos bancos de
redação Vestibular UOL e Educação UOL; o artigo afirma que os autores são
alunos do ensino médio, mas não há idade, série ou escola por redação, nem
descrição de como isso foi verificado. Além disso, é a fonte que mais pesa
na classe "menor" (~30 mil de ~60 mil textos) e a que tem o pior
leave-one-source-out (acerto ~0,01 quando fica fora do treino).

Teste: compara o leave-one-source-out das OUTRAS 5 fontes em três
variantes do treino:
  - com_essay          : como hoje;
  - com_essay_balanc.  : como hoje, mas com a classe mais numerosa
                         subamostrada para 50/50 em cada rodada — controle:
                         tirar uma fonte do treino também muda a proporção
                         das classes, e sem este controle não daria para
                         separar o efeito do Essay-BR do efeito do balanceamento;
  - sem_essay_corte_b2w: Essay-BR removido e só adultos do B2W cortados até
                         50/50, UMA vez (igual ao balanceamento do dataset
                         real); o LOSO roda sobre esse conjunto sem
                         rebalancear de novo. Mesmo protocolo de com_essay,
                         então é a comparação principal;
  - sem_essay          : Essay-BR removido do treino;
  - sem_essay_balanc.  : Essay-BR removido E a classe mais numerosa
                         subamostrada (seed 42) para voltar a 50/50. Sem isso, a
                         remoção deixa o treino ~1/3 menor e ~2/3 maior, e
                         o modelo passaria a prever mais "maior" só pela
                         proporção — o que mudaria o acerto nas fontes de
                         menores por um motivo que não é o Essay-BR.

O F1 geral é medido na validação SEM as linhas do Essay-BR, para as três
variantes serem avaliadas no mesmo conjunto. Mesmos algoritmos e TF-IDF de
scripts/exploratorio/comparar_algoritmos_tfidf.py.

Uso:
    python scripts/exploratorio/testar_sem_essay_br.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/sem_essay_br/sem_essay_br.{txt,csv}
      (gráficos: scripts/exploratorio/gerar_graficos.py -> outputs/plots/sem_essay_br/)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42
ESSAY = "Essay-BR"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fontes import TODAS_FONTES  # noqa: E402  (lista única de fontes, v0.2.0)

OUTRAS_FONTES = [f for f in TODAS_FONTES if f != "Essay-BR"]
ALGORITMOS = {
    "Naive Bayes": lambda: MultinomialNB(),
    "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
    "SVM linear": lambda: LinearSVC(random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
}
VARIANTES = ["com_essay", "sem_essay_corte_b2w", "com_essay_balanceado", "sem_essay", "sem_essay_balanceado"]
OUT_DIR = Path("outputs/results/sem_essay_br")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def cortar_b2w(train: pd.DataFrame) -> pd.DataFrame:
    """Tira o Essay-BR e corta SÓ adultos do B2W (amostragem aleatória, seed 42) até as classes
    ficarem 50/50. Menores reais do B2W, C-ORAL-BRASIL e Discurso & Gramática ficam inteiros."""
    tr = train[train["source"] != ESSAY]
    excesso = int((~tr["underage"]).sum() - tr["underage"].sum())
    b2w_adulto = tr[(tr["source"] == "B2W-Reviews") & (~tr["underage"])]
    if excesso <= 0:
        return tr
    if excesso > len(b2w_adulto):
        raise ValueError("adultos do B2W insuficientes para balancear")
    remover = b2w_adulto.sample(n=excesso, random_state=SEED).index
    return tr.drop(index=remover)


def montar_treino(train: pd.DataFrame, variante: str) -> pd.DataFrame:
    tr = train if variante.startswith("com_essay") else train[train["source"] != ESSAY]
    if variante.endswith("balanceado"):
        # subamostra a classe mais numerosa até o tamanho da outra (qual é a
        # maior depende da rodada: sem o B2W, por exemplo, sobram mais menores)
        n = int(tr["underage"].value_counts().min())
        tr = tr.groupby("underage", group_keys=False).sample(n=n, random_state=SEED)
    return tr


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]

    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    val_sem_essay = val[val["source"] != ESSAY]
    print(f"train: {len(train):,} | val sem Essay-BR: {len(val_sem_essay):,}")

    linhas, composicao = [], {}
    for variante in VARIANTES:
        if variante == "sem_essay_corte_b2w":
            # mesmo protocolo do dataset real: balanceia UMA vez e o LOSO roda sobre esse conjunto
            base = cortar_b2w(train)
            rodadas = [("todas", base, val_sem_essay)] + [
                (f, base[base["source"] != f], val[val["source"] == f]) for f in OUTRAS_FONTES]
        else:
            base = montar_treino(train, variante)
            rodadas = [("todas", base, val_sem_essay)]
            for f in OUTRAS_FONTES:
                rodadas.append((f, montar_treino(train[train["source"] != f], variante), val[val["source"] == f]))
        composicao[variante] = (len(base), float(base["underage"].mean()),
                                base["source"].value_counts().to_dict())
        res = {a: {} for a in ALGORITMOS}
        for rodada, tr, va in rodadas:
            vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
            X_tr = vec.fit_transform(tr["text_model"].astype(str))
            X_va = vec.transform(va["text_model"].astype(str))
            y_tr, y_va = tr["underage"].astype(int), va["underage"].astype(int).to_numpy()
            for nome, fabrica in ALGORITMOS.items():
                pred = fabrica().fit(X_tr, y_tr).predict(X_va)
                if rodada == "todas":
                    res[nome]["f1_val_sem_essay"] = f1_score(y_va, pred, average="macro")
                else:
                    res[nome][f"loso_{rodada}"] = float((pred == y_va).mean())
            print(f"  [{variante:21s}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)", flush=True)
        for nome, r in res.items():
            r["loso_media"] = float(np.mean([r[f"loso_{f}"] for f in OUTRAS_FONTES]))
            linhas.append({"variante": variante, "algoritmo": nome, **r})

    df = pd.DataFrame(linhas)
    df = df[["variante", "algoritmo", "f1_val_sem_essay", "loso_media"] + [f"loso_{f}" for f in OUTRAS_FONTES]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "sem_essay_br.csv", index=False)

    rel = [f"O Essay-BR prejudica a generalização? LOSO nas outras {len(OUTRAS_FONTES)} fontes, com e sem Essay-BR no treino",
           f"TF-IDF max_features={max_features:,}, ngram_range={ngram_range}", "", "Treino completo de cada variante:"]
    for v, (n, fm, por_fonte) in composicao.items():
        rel.append(f"  {v:22s}: {n:,} textos, {fm:.1%} menor | " + ", ".join(f"{k} {c:,}" for k, c in por_fonte.items()))
    rel += ["", "f1_val_sem_essay = F1 macro na validação sem Essay-BR; loso_* = acerto na fonte excluída", ""]
    for v in VARIANTES:
        rel += [f"=== {v} ===", df[df["variante"] == v].drop(columns="variante").to_string(index=False, float_format="%.4f"), ""]
    (OUT_DIR / "sem_essay_br.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/sem_essay_br.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
