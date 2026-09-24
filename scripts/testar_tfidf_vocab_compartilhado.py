"""
scripts/testar_tfidf_vocab_compartilhado.py

Teste de controle sugerido pelo orientador em resposta ao achado do
leave-one-source-out (ver outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out.txt):
como B2W-Reviews é 100% "maior" e as outras três fontes são 100% "menor",
qualquer atributo que capture DOMÍNIO/GÊNERO TEXTUAL (vocabulário de review
de produto, marcações do CHAT, estrutura de redação escolar) já resolve a
tarefa binária sem o modelo precisar de nenhum sinal real de idade.

Lógica do controle: restringe o vocabulário do TF-IDF a termos (uni+bigramas,
mesmo ngram_range do baseline) que aparecem em pelo menos DUAS fontes
diferentes no treino. Um termo exclusivo de uma única fonte é, por
construção, indistinguível de um marcador de fonte — removê-lo do
vocabulário elimina o atalho "reconheço o gênero textual" sem tocar em
nenhum termo que já demonstrou atravessar fontes. O vocabulário resultante
é cortado para o mesmo teto de max_features do baseline (configs/config.yaml,
50.000 termos), mantendo os mais frequentes no corpus — mesmo critério de
desempate do TfidfVectorizer — pra comparar com o original em igualdade de
tamanho de vocabulário.

Três leituras possíveis do resultado (ver discussão do orientador):
  1. Acurácia cai para perto do baseline de classe majoritária -> o sinal
     capturado hoje é quase inteiramente de domínio/fonte, não de idade.
  2. Acurácia cai bastante mas fica consistentemente acima do baseline
     majoritário -> existe algum sinal de idade além do vocabulário
     específico de domínio.
  3. Acurácia permanece próxima da original -> cenário mais suspeito, já
     que remover vocabulário compartilhado não elimina diferenças
     estruturais entre os gêneros textuais das fontes (ex.:
     comprimento médio de frase, pontuação residual, etc. não capturados
     aqui, já que o TF-IDF é só sobre "text_model").

Usa só treino + VALIDAÇÃO (o teste fica reservado pra avaliação final única
— mesmo critério do ablacao_leave_one_source_out.py).

Uso:
    python scripts/testar_tfidf_vocab_compartilhado.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/controle_vocab_compartilhado.txt
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fontes import TODAS_FONTES as FONTES  # noqa: E402  (lista única de fontes, v0.2.0)
MIN_FONTES = 2  # termo precisa aparecer em pelo menos essas N fontes distintas


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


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


def avaliar_por_fonte(vectorizer, clf, val: pd.DataFrame, lines: list) -> float:
    X_val = vectorizer.transform(val["text_model"].astype(str))
    y_val = val["underage"].astype(int)
    pred = clf.predict(X_val)

    acc_geral = accuracy_score(y_val, pred)
    f1_geral = f1_score(y_val, pred, average="macro")
    lines.append(f"  Geral (todas as fontes) — Acurácia: {acc_geral:.4f}  |  F1 macro: {f1_geral:.4f}")

    val = val.copy()
    val["previsto"] = pred
    val["acertou"] = val["previsto"].values == y_val.values

    for fonte in FONTES:
        subset = val[val["source"] == fonte]
        if subset.empty:
            continue
        recall = subset["acertou"].mean()
        lines.append(f"    {fonte:22s}: recall {recall:.4f}  (n={len(subset):,})")

    return acc_geral


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    max_features = cfg["max_features"]

    report_lines = [
        "Teste de controle: TF-IDF restrito a vocabulário compartilhado entre fontes",
        f"ngram_range={ngram_range}, min_fontes={MIN_FONTES}",
        "Objetivo: eliminar termos exclusivos de uma única fonte (atalho de",
        "domínio/gênero textual) e ver se a acurácia sobrevive sem eles.",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,}")

    y_val = val["underage"].astype(int)
    baseline_majoritario = max(y_val.mean(), 1 - y_val.mean())
    report_lines.append(
        f"\nBaseline de classe majoritária (validação): {baseline_majoritario:.4f}"
    )
    print(f"\n📊 Baseline de classe majoritária (validação): {baseline_majoritario:.4f}")

    print("\n=== ORIGINAL: TF-IDF sem restrição (max_features={:,}) ===".format(max_features))
    report_lines.append(f"\n=== ORIGINAL: TF-IDF sem restrição (max_features={max_features:,}) ===")
    vec_original = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train_original = vec_original.fit_transform(train["text_model"].astype(str))
    clf_original = MultinomialNB()
    clf_original.fit(X_train_original, train["underage"].astype(int))
    acc_original = avaliar_por_fonte(vec_original, clf_original, val, report_lines)
    for line in report_lines[-(1 + len(FONTES)):]:
        print(line)

    print(f"\n=== CONTROLE: vocabulário restrito a termos em >= {MIN_FONTES} fontes ===")
    report_lines.append(f"\n=== CONTROLE: vocabulário restrito a termos em >= {MIN_FONTES} fontes ===")
    termos_compartilhados = construir_vocabulario_compartilhado(
        train, ngram_range, MIN_FONTES, max_features, report_lines
    )

    vec_controle = TfidfVectorizer(vocabulary=termos_compartilhados, ngram_range=ngram_range)
    X_train_controle = vec_controle.fit_transform(train["text_model"].astype(str))
    clf_controle = MultinomialNB()
    clf_controle.fit(X_train_controle, train["underage"].astype(int))
    acc_controle = avaliar_por_fonte(vec_controle, clf_controle, val, report_lines)
    for line in report_lines[-(1 + len(FONTES)):]:
        print(line)

    print("\n=== INTERPRETAÇÃO ===")
    interpretacao = [
        "\n=== INTERPRETAÇÃO ===",
        f"Acurácia original (vocabulário livre)   : {acc_original:.4f}",
        f"Acurácia controle (vocabulário >= {MIN_FONTES} fontes): {acc_controle:.4f}",
        f"Baseline classe majoritária             : {baseline_majoritario:.4f}",
        "",
    ]
    margem = 0.03  # tolerância acima do baseline majoritário pra considerar "perto do acaso"
    if acc_controle <= baseline_majoritario + margem:
        veredito = (
            "Cenário 1: acurácia caiu para perto do baseline de classe majoritária. "
            "O sinal capturado pelo baseline original é majoritariamente de domínio/fonte, "
            "não de idade — condiz com o achado do leave-one-source-out."
        )
    elif acc_controle < acc_original - margem:
        veredito = (
            "Cenário 2: acurácia caiu bastante mas ficou consistentemente acima do "
            "baseline de classe majoritária. Há algum sinal de idade além do "
            "vocabulário específico de domínio, mas a maior parte do desempenho "
            "original ainda depende de termos exclusivos de fonte."
        )
    else:
        veredito = (
            "Cenário 3 (mais suspeito): acurácia permaneceu próxima da original. "
            "Remover vocabulário exclusivo de fonte não eliminou o sinal — "
            "provavelmente porque as diferenças estruturais entre os gêneros "
            "textuais das fontes (combinações de termos compartilhados, "
            "não os termos isolados) ainda bastam para separar as fontes. Vale "
            "cruzar com o leave-one-source-out usando esse mesmo vocabulário "
            "restrito antes de concluir que há sinal de idade genuíno."
        )
    interpretacao.append(veredito)
    print("\n".join(interpretacao))
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/tfidf_naive_bayes/controle_vocab_compartilhado.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
