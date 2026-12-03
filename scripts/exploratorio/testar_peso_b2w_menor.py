"""
scripts/exploratorio/testar_peso_b2w_menor.py

Ideia testada: em vez de rebalancear as QUATRO fontes entre si (o que não
resolve o confundimento — ver discussão registrada no projeto), dar mais
peso especificamente aos poucos exemplos de "menor" dentro do B2W-Reviews
(os 354 avaliadores reais com idade real <18 — ver
src/collection/collect_b2w.py) durante o treino do baseline GERAL (as
todas as fontes juntas). A lógica: são os únicos contra-exemplos do
dataset onde idade varia sem trocar de gênero textual; se o modelo
"presta mais atenção" neles (via sample_weight no Naive Bayes), talvez
extraia mais sinal de idade real sem precisar de dado novo — mesmo
princípio do scripts/artigo/experimento_b2w_idade_real.py (rebalancear DENTRO do B2W já
mostrou sinal, ROC-AUC 0.57 -> 0.66), agora aplicado ao classificador
completo, não só ao B2W isolado.

Testa uma varredura de multiplicadores de peso (1x = baseline original,
até "balanceado" = peso suficiente pra igualar a massa total de menor e
maior DENTRO do B2W), medindo o impacto na acurácia geral e por fonte —
principalmente se a recall do B2W-menor melhora sem destruir o resto.

Usa só treino + validação (teste reservado pra avaliação final única).

Uso:
    python scripts/exploratorio/testar_peso_b2w_menor.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/teste_peso_b2w_menor.txt
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fontes import TODAS_FONTES as FONTES  # noqa: E402  (lista única de fontes, v0.2.0)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def avaliar_por_fonte_classe(vectorizer, clf, val: pd.DataFrame, y_val, lines: list) -> dict:
    X_val = vectorizer.transform(val["text_model"].astype(str))
    pred = clf.predict(X_val)

    acc_geral = accuracy_score(y_val, pred)
    f1_geral = f1_score(y_val, pred, average="macro")
    lines.append(f"  Geral — Acurácia: {acc_geral:.4f}  |  F1 macro: {f1_geral:.4f}")

    val = val.copy()
    val["previsto"] = pred
    val["acertou"] = val["previsto"].values == y_val.values

    recall_b2w_menor = None
    for fonte in FONTES:
        subset = val[val["source"] == fonte]
        if subset.empty:
            continue
        recall_geral_fonte = subset["acertou"].mean()
        lines.append(f"    {fonte:22s}: recall {recall_geral_fonte:.4f}  (n={len(subset):,})")
        if fonte == "B2W-Reviews":
            sub_menor = subset[subset["underage"]]
            sub_maior = subset[~subset["underage"]]
            r_menor = sub_menor["acertou"].mean() if len(sub_menor) else float("nan")
            r_maior = sub_maior["acertou"].mean() if len(sub_maior) else float("nan")
            lines.append(f"      ↳ B2W menor (n={len(sub_menor)}): recall {r_menor:.4f}")
            lines.append(f"      ↳ B2W maior (n={len(sub_maior)}): recall {r_maior:.4f}")
            recall_b2w_menor = r_menor

    return {"acc": acc_geral, "f1_macro": f1_geral, "recall_b2w_menor": recall_b2w_menor}


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    max_features = cfg["max_features"]

    report_lines = [
        "Teste: dar mais peso aos menores reais do B2W-Reviews no baseline GERAL (todas as fontes)",
        f"ngram_range={ngram_range}, max_features={max_features}",
        "Objetivo: extrair mais sinal dos únicos contra-exemplos do dataset (idade real",
        "variando dentro do mesmo gênero textual) sem coletar dado novo.",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,}")

    b2w_train = train[train["source"] == "B2W-Reviews"]
    n_b2w_menor = int(b2w_train["underage"].sum())
    n_b2w_maior = int((~b2w_train["underage"]).sum())
    peso_balanceado = n_b2w_maior / n_b2w_menor
    print(f"  B2W no treino: {n_b2w_menor} menores, {n_b2w_maior:,} maiores "
          f"(peso p/ balancear: {peso_balanceado:.1f}x)")
    report_lines.append(
        f"\nB2W no treino: {n_b2w_menor} menores, {n_b2w_maior:,} maiores "
        f"(peso p/ balancear internamente: {peso_balanceado:.1f}x)"
    )

    y_train = train["underage"].astype(int)
    y_val = val["underage"].astype(int)

    print("\n🔤 Vetorizando (uma vez, reaproveitado em todas as rodadas)...")
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(train["text_model"].astype(str))

    is_b2w_menor_train = ((train["source"] == "B2W-Reviews") & (train["underage"])).to_numpy()

    multiplicadores = [1, 10, 50, round(peso_balanceado)]
    resultados = []
    for mult in multiplicadores:
        titulo = f"\n=== Peso {mult}x nos {n_b2w_menor} exemplos de B2W-menor ==="
        print(titulo)
        report_lines.append(titulo)

        sample_weight = np.ones(len(train))
        sample_weight[is_b2w_menor_train] = mult

        clf = MultinomialNB()
        clf.fit(X_train, y_train, sample_weight=sample_weight)
        res = avaliar_por_fonte_classe(vectorizer, clf, val, y_val, report_lines)
        for line in report_lines[-(3 + len(FONTES)):]:
            print(line)
        resultados.append((mult, res))

    print("\n=== INTERPRETAÇÃO ===")
    interpretacao = ["\n=== INTERPRETAÇÃO ==="]
    base_acc = resultados[0][1]["acc"]
    base_recall_menor = resultados[0][1]["recall_b2w_menor"]
    melhor = max(resultados, key=lambda r: r[1]["recall_b2w_menor"])
    interpretacao.append(
        f"Peso 1x (baseline): acurácia geral {base_acc:.4f}, recall B2W-menor {base_recall_menor:.4f}"
    )
    interpretacao.append(
        f"Melhor recall B2W-menor: peso {melhor[0]}x -> recall {melhor[1]['recall_b2w_menor']:.4f} "
        f"(acurácia geral caiu para {melhor[1]['acc']:.4f}, delta {melhor[1]['acc'] - base_acc:+.4f})"
    )
    if melhor[1]["recall_b2w_menor"] - base_recall_menor > 0.15 and (base_acc - melhor[1]["acc"]) < 0.05:
        interpretacao.append(
            "Dar mais peso aos menores reais do B2W melhora a recall deles sem destruir a "
            "acurácia geral — sinaliza que há sim algum sinal de idade real que o modelo "
            "ignora por padrão (porque é um caso raro dentro de uma fonte dominada por "
            "'maior'). Vale considerar essa reponderação como parte do baseline final, não "
            "só como teste pontual."
        )
    else:
        interpretacao.append(
            "Dar mais peso aos menores reais do B2W só troca erro por erro: melhora a "
            "recall deles às custas de piorar bastante o resto (ou não melhora o suficiente "
            "pra compensar). Não é uma reponderação simples que resolve — reforça que o "
            "gargalo é falta de DADO (mais exemplos de menor em gêneros diferentes), não um "
            "ajuste de peso no treino."
        )
    print("\n".join(interpretacao))
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/tfidf_naive_bayes/teste_peso_b2w_menor.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
