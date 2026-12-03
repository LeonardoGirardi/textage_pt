"""
src/avaliacao.py

Funções e constantes de avaliação compartilhadas por mais de um script de
scripts/. Ficavam em scripts/exploratorio/testar_fala_adulta_nova.py e em
scripts/artigo/testar_tfidf_vocab_compartilhado.py, de onde os outros scripts as
importavam; foram movidas para cá, sem nenhuma mudança de comportamento,
para que os scripts de scripts/artigo/ e de scripts/exploratorio/ possam
compartilhá-las.

  SEED, TETO_TREINO, ORIGINAIS, ALGORITMOS   configuração dos testes de fontes novas
  load_config                                lê configs/config.yaml
  preparar_nova                              prepara uma fonte candidata (normaliza,
                                             filtra 3-100 palavras, divide 85/15 por grupo)
  construir_vocabulario_compartilhado        vocabulário restrito a termos presentes
                                             em pelo menos N fontes distintas

Quem usa:
  preparar_nova, ORIGINAIS, ALGORITMOS, SEED, load_config
      scripts/artigo/avaliar_dataset_oficial.py
      scripts/exploratorio/testar_cada_fonte_nova.py
      scripts/exploratorio/testar_olimpiada.py
      scripts/exploratorio/testar_olimpiada_sem_essay_br.py
      scripts/exploratorio/testar_fala_adulta_nova.py
      scripts/exploratorio/experimento_modalidade_escrita.py (load_config)
  construir_vocabulario_compartilhado
      scripts/artigo/testar_tfidf_vocab_compartilhado.py
      scripts/exploratorio/ablacao_leave_one_source_out_vocab_compartilhado.py
"""

import zlib

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.fontes import TODAS_FONTES as FONTES
from src.modeling.tokenize_for_model import normalize_for_tokens

SEED = 42
TETO_TREINO = 5_000

ORIGINAIS = ["CHILDES-PT", "Essay-BR", "Redações do 5º ano", "B2W-Reviews", "C-ORAL-BRASIL", "Discurso & Gramática"]
ALGORITMOS = {
    "Naive Bayes": lambda: MultinomialNB(),
    "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
    "SVM linear": lambda: LinearSVC(random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
}


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def preparar_nova(arquivo: str, nome: str):
    df = pd.read_csv(f"data/processed/{arquivo}.csv")
    df["source"] = nome
    df["text_model"] = df["text"].astype(str).map(normalize_for_tokens)
    n = df["text_model"].str.split().str.len()
    df = df[(n >= 3) & (n <= 100)]
    # 85/15 por grupo, determinístico (hash do group_id)
    val_mask = df["group_id"].astype(str).map(lambda g: zlib.crc32(g.encode()) % 100 < 15)
    tr, va = df[~val_mask], df[val_mask]
    menores = tr[tr["underage"]]
    adultos = tr[~tr["underage"]]
    adultos = adultos.sample(n=min(TETO_TREINO, len(adultos)), random_state=SEED)
    va = pd.concat([va[va["underage"]], va[~va["underage"]].sample(n=min(1_000, int((~va["underage"]).sum())),
                                                                    random_state=SEED)])
    return pd.concat([menores, adultos]), va


def construir_vocabulario_compartilhado(
    train: pd.DataFrame,
    ngram_range: tuple,
    min_fontes: int,
    max_features: int,
    lines: list,
    fontes: list = FONTES,
) -> list:
    """
    Identifica, entre TODOS os termos (uni+bigramas) que aparecem no
    treino, quais ocorrem em pelo menos `min_fontes` fontes distintas, e
    corta pro teto `max_features` mantendo os termos mais frequentes no
    corpus — mesmo critério de desempate que o TfidfVectorizer usa
    internamente pro seu próprio max_features, o que torna a comparação
    com o baseline ORIGINAL (também limitado a max_features) mais justa
    em termos de tamanho de vocabulário.

    Estratégia: vetoriza o treino inteiro uma única vez contra o
    vocabulário candidato completo (contagem, não binário, pra poder
    rankear por frequência), soma por fonte pra contar em quantas fontes
    cada termo aparece pelo menos uma vez, filtra por `min_fontes` e por
    fim aplica o teto de tamanho.
    """
    print(f"  🔎 Levantando vocabulário candidato (ngram_range={ngram_range})...")
    candidate_vec = CountVectorizer(ngram_range=ngram_range, min_df=1)
    X_count = candidate_vec.fit_transform(train["text_model"].astype(str))
    vocab_terms = candidate_vec.get_feature_names_out()
    freq_total = np.asarray(X_count.sum(axis=0)).ravel()  # p/ rankear como o max_features do sklearn
    print(f"    Vocabulário candidato: {len(vocab_terms):,} termos")
    lines.append(f"Vocabulário candidato (todos os termos do treino): {len(vocab_terms):,}")

    X_bin = X_count.copy()
    X_bin.data[:] = 1  # binariza in-place (só há entradas > 0 numa matriz esparsa)

    presenca_por_fonte = np.zeros((len(fontes), len(vocab_terms)), dtype=bool)
    for i, fonte in enumerate(fontes):
        idx = np.flatnonzero((train["source"] == fonte).to_numpy())
        if len(idx) == 0:
            continue
        presenca_por_fonte[i] = np.asarray(X_bin[idx].sum(axis=0)).ravel() > 0

    n_fontes_por_termo = presenca_por_fonte.sum(axis=0)
    mask_compartilhado = n_fontes_por_termo >= min_fontes
    termos_idx = np.flatnonzero(mask_compartilhado)

    print(
        f"    Termos em >= {min_fontes} fontes: {len(termos_idx):,} "
        f"({len(termos_idx) / len(vocab_terms) * 100:.1f}% do candidato)"
    )
    lines.append(
        f"Termos que aparecem em >= {min_fontes} fontes distintas: "
        f"{len(termos_idx):,} ({len(termos_idx) / len(vocab_terms) * 100:.1f}% do candidato)"
    )

    for n in range(1, len(fontes) + 1):
        c = int((n_fontes_por_termo == n).sum())
        print(f"      exclusivos de exatamente {n} fonte(s): {c:,}")
        lines.append(f"  exclusivos de exatamente {n} fonte(s): {c:,}")

    if len(termos_idx) > max_features:
        # entre os termos compartilhados, mantém os max_features mais
        # frequentes no corpus (desempate igual ao TfidfVectorizer)
        top_idx = termos_idx[np.argsort(-freq_total[termos_idx])[:max_features]]
    else:
        top_idx = termos_idx

    termos_compartilhados = vocab_terms[top_idx].tolist()
    print(f"    Após teto de {max_features:,} termos: {len(termos_compartilhados):,} termos")
    lines.append(f"Após teto de {max_features:,} termos (mais frequentes): {len(termos_compartilhados):,} termos")

    return termos_compartilhados
