"""
scripts/ablacao_leave_one_source_out_vocab_compartilhado.py

Combina os dois testes anteriores pra fechar a lacuna que o teste de
controle (scripts/testar_tfidf_vocab_compartilhado.py) deixou em aberto:
mesmo restringindo o vocabulário a termos em >= 2 fontes, a acurácia geral
caiu pouco (0.9705 -> 0.9616, ver outputs/results/tfidf_naive_bayes/controle_vocab_compartilhado.txt)
— Cenário 3 (mais suspeito), sugerindo que o confundimento fonte/idade não
está concentrado em termos exclusivos de domínio, mas em diferenças
estruturais mais difusas entre os gêneros textuais.

Este script testa isso mais a fundo repetindo o leave-one-source-out
(ablacao_leave_one_source_out.py) mas com o vocabulário do TF-IDF já
restrito a termos compartilhados ENTRE AS FONTES QUE SOBRAM NO TREINO
(min_fontes=2, teto de max_features do baseline) a cada rodada. Lógica:

  - Se a recall da fonte excluída continuar desabando mesmo sem termos
    exclusivos de fonte no vocabulário, o sinal que o baseline usa pra
    "reconhecer" uma fonte não está em vocabulário específico algum —
    está em como as fontes COMPARTILHADAS combinam/pesam os termos
    comuns (registro, frequência relativa, etc.), reforçando que não há
    sinal de idade genuíno que generalize entre gêneros textuais.
  - Se a recall da fonte excluída se recuperar bem em relação ao
    leave-one-source-out original (ablacao_leave_one_source_out.py),
    isso sugeriria que o que atrapalhava a generalização era justamente
    vocabulário exclusivo de fonte — e removê-lo ajuda o modelo a
    generalizar melhor pra fontes não vistas.

Usa só treino + VALIDAÇÃO (teste reservado pra avaliação final única).

Uso:
    python scripts/ablacao_leave_one_source_out_vocab_compartilhado.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out_vocab_compartilhado.txt
"""

import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from testar_tfidf_vocab_compartilhado import construir_vocabulario_compartilhado  # noqa: E402

FONTES_MENOR = ["CHILDES-PT", "Essay-BR", "Redações do 5º ano"]
FONTES_MAIOR = ["B2W-Reviews", "C-ORAL-BRASIL"]
FONTE_MISTA = "Discurso & Gramática"
TODAS_FONTES = FONTES_MENOR + FONTES_MAIOR + [FONTE_MISTA]
MIN_FONTES = 2


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def avaliar_por_fonte(vectorizer, clf, val: pd.DataFrame, lines: list, fonte_excluida: str = None) -> dict:
    X_val = vectorizer.transform(val["text_model"].astype(str))
    y_val = val["underage"].astype(int)
    pred = clf.predict(X_val)

    acc_geral = accuracy_score(y_val, pred)
    f1_geral = f1_score(y_val, pred, average="macro")
    lines.append(f"  Geral (todas as fontes) — Acurácia: {acc_geral:.4f}  |  F1 macro: {f1_geral:.4f}")

    val = val.copy()
    val["previsto"] = pred
    val["acertou"] = val["previsto"].values == y_val.values

    recalls = {}
    for fonte in TODAS_FONTES:
        subset = val[val["source"] == fonte]
        if subset.empty:
            continue
        recall = subset["acertou"].mean()
        recalls[fonte] = recall
        marca = "  <-- EXCLUÍDA DO TREINO" if fonte == fonte_excluida else ""
        lines.append(f"    {fonte:22s}: recall {recall:.4f}  (n={len(subset):,}){marca}")

    return recalls


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    max_features = cfg["max_features"]

    report_lines = [
        "Ablação leave-one-source-out com vocabulário restrito a termos compartilhados",
        f"ngram_range={ngram_range}, max_features={max_features}, min_fontes={MIN_FONTES}",
        "Igual a ablacao_leave_one_source_out.py, mas o TF-IDF só usa termos que",
        "aparecem em >= 2 das fontes que restam no treino a cada rodada — elimina",
        "o atalho de vocabulário exclusivo de fonte antes de medir generalização.",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,}")

    print("\n=== CONTROLE: todas as fontes no treino (vocabulário restrito) ===")
    report_lines.append("\n=== CONTROLE: todas as fontes no treino (vocabulário restrito) ===")
    termos = construir_vocabulario_compartilhado(
        train, ngram_range, MIN_FONTES, max_features, report_lines, fontes=TODAS_FONTES
    )
    vec = TfidfVectorizer(vocabulary=termos, ngram_range=ngram_range)
    X_train = vec.fit_transform(train["text_model"].astype(str))
    clf = MultinomialNB()
    clf.fit(X_train, train["underage"].astype(int))
    avaliar_por_fonte(vec, clf, val, report_lines)
    for line in report_lines[-(1 + len(TODAS_FONTES)):]:
        print(line)

    recalls_excluida_restrito = {}
    recalls_excluida_livre = {}
    for fonte in TODAS_FONTES:
        train_subset = train[train["source"] != fonte]
        fontes_restantes = [f for f in TODAS_FONTES if f != fonte]

        titulo = f"\n=== SEM '{fonte}' NO TREINO (vocabulário LIVRE, referência) ==="
        print(titulo)
        report_lines.append(titulo)
        report_lines.append(f"  treino sem '{fonte}': {len(train_subset):,} linhas (era {len(train):,})")

        vec_livre = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        X_train_livre = vec_livre.fit_transform(train_subset["text_model"].astype(str))
        clf_livre = MultinomialNB()
        clf_livre.fit(X_train_livre, train_subset["underage"].astype(int))
        recalls_livre = avaliar_por_fonte(vec_livre, clf_livre, val, report_lines, fonte_excluida=fonte)
        recalls_excluida_livre[fonte] = recalls_livre[fonte]
        for line in report_lines[-(1 + len(TODAS_FONTES)):]:
            print(line)

        titulo = f"\n=== SEM '{fonte}' NO TREINO (vocabulário restrito às fontes restantes) ==="
        print(titulo)
        report_lines.append(titulo)
        print(f"  treino sem '{fonte}': {len(train_subset):,} linhas (era {len(train):,})")
        report_lines.append(f"  treino sem '{fonte}': {len(train_subset):,} linhas (era {len(train):,})")

        termos = construir_vocabulario_compartilhado(
            train_subset, ngram_range, MIN_FONTES, max_features, report_lines, fontes=fontes_restantes
        )
        vec = TfidfVectorizer(vocabulary=termos, ngram_range=ngram_range)
        X_train_subset = vec.fit_transform(train_subset["text_model"].astype(str))
        clf = MultinomialNB()
        clf.fit(X_train_subset, train_subset["underage"].astype(int))

        recalls = avaliar_por_fonte(vec, clf, val, report_lines, fonte_excluida=fonte)
        recalls_excluida_restrito[fonte] = recalls[fonte]
        for line in report_lines[-(1 + len(TODAS_FONTES)):]:
            print(line)

    print("\n=== COMPARAÇÃO: recall da fonte excluída, vocabulário livre vs. restrito ===")
    comparacao = ["\n=== COMPARAÇÃO: recall da fonte excluída, vocabulário livre vs. restrito ==="]
    for fonte in TODAS_FONTES:
        original = recalls_excluida_livre[fonte]
        restrito = recalls_excluida_restrito[fonte]
        comparacao.append(
            f"  {fonte:22s}: livre {original:.4f}  ->  restrito {restrito:.4f}  "
            f"(delta {restrito - original:+.4f})"
        )
    print("\n".join(comparacao))
    report_lines.extend(comparacao)

    print("\n=== INTERPRETAÇÃO ===")
    media_delta = sum(recalls_excluida_restrito[f] - recalls_excluida_livre[f] for f in TODAS_FONTES) / len(TODAS_FONTES)
    if media_delta > 0.10:
        veredito = (
            "A recall da fonte excluída recuperou de forma consistente com o vocabulário "
            "restrito. Isso sugere que vocabulário exclusivo de fonte era, sim, parte "
            "relevante do que atrapalhava a generalização — sem ele, o modelo generaliza "
            "melhor pra fontes não vistas (ainda que talvez não o suficiente pra indicar "
            "sinal de idade genuíno; ver os valores absolutos de recall acima)."
        )
    else:
        veredito = (
            "A recall da fonte excluída continua desabando mesmo com o vocabulário "
            "restrito a termos compartilhados. Isso fecha a dúvida do Cenário 3 do teste "
            "de controle: o confundimento fonte/idade não está em vocabulário exclusivo "
            "de domínio — está em como os termos COMUNS às fontes se combinam/pesam de "
            "forma diferente em cada gênero textual. Confirma, com mais rigor, que o "
            "baseline TF-IDF + Naive Bayes não captura sinal de idade que generalize "
            "entre fontes, em nenhum recorte de vocabulário testado até agora."
        )
    interpretacao = ["\n=== INTERPRETAÇÃO ===", veredito]
    print(veredito)
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out_vocab_compartilhado.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
