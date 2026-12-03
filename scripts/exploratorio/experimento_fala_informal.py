"""
scripts/exploratorio/experimento_fala_informal.py

Teste sugerido pelo Leo (22/09/2026): CHILDES-PT e C-ORAL-BRASIL são as
ÚNICAS duas fontes de FALA ESPONTÂNEA/informal do dataset (as outras 4 são
texto escrito — review, redação). Não é um par perfeitamente controlado
(metodologia de coleta e tópico diferem — criança brincando vs. adulto em
conversa cotidiana), mas é a aproximação mais próxima que o dataset tem de
"fala informal-menor" vs. "fala informal-maior": mesma MODALIDADE (falada),
classes opostas.

Pergunta: um modelo que nunca viu texto ESCRITO (nenhum dos 4 gêneros
escritos, só as duas fontes faladas) generaliza melhor entre si do que no
leave-one-source-out geral (que mistura fala e escrita)?

Limitação importante: CHILDES-PT é 100% menor (crianças até 12 anos, ver
src/collection/collect_childes_pt.py) — não tem NENHUM exemplo "maior"
pra treinar um classificador binário sozinho. C-ORAL-BRASIL, por outro
lado, tem os dois lados (idade real por falante, faixa etária M = menor,
A-D = maior — ver src/collection/collect_coral.py), então só dá pra
treinar "sozinho" com C-ORAL-BRASIL, não com CHILDES-PT isolado.

Três treinos (TF-IDF + Naive Bayes, mesmo setup do baseline):
  1. Treinado SÓ em C-ORAL-BRASIL, SEM balancear — mede se o modelo
     reconhece CHILDES-PT (nunca visto) como "menor" só a partir do
     sinal de fala espontânea, sem nenhuma distração de vocabulário
     escrito. PROBLEMA (descoberto rodando pela primeira vez, 22/09/2026):
     C-ORAL-BRASIL sozinho é 98,1% "maior" (só 285 de 14.915 linhas de
     treino são "menor") — isso sozinho já enviesa o classificador a
     prever "maior" quase sempre, misturando o efeito de MODALIDADE
     (o que queríamos medir) com o efeito de DESBALANCEAMENTO DE CLASSE
     (artefato do desenho do teste, não do fenômeno). Mantido no
     relatório só como registro do problema, não como resultado válido.
  1b. Treinado SÓ em C-ORAL-BRASIL, mas com undersampling do "maior" até
      igualar aos 285 "menor" (mesmo princípio de balanceamento usado no
      dataset geral, agora dentro da própria fonte) — isola o efeito de
      modalidade, removendo o confundimento de classe do teste 1.
  2. Treinado nas DUAS fontes faladas combinadas (sem balancear — CHILDES-PT
     entra com todas as linhas, que já são maioria "menor" no par) —
     referência/controle de quanto ajuda ter as duas fontes de fala juntas.

Comparar a recall do CHILDES-PT aqui com a do leave-one-source-out geral
(outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out.txt,
onde excluir CHILDES-PT dá recall 0.1699 treinando com as outras 5
fontes, incluindo 4 escritas) — se restringir a fala melhorar ou piorar
essa recall, é evidência sobre se controlar por MODALIDADE (falado vs.
escrito) ajuda a isolar sinal de idade.

Usa só treino + validação (teste reservado pra avaliação final única).

Uso:
    python scripts/exploratorio/experimento_fala_informal.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/experimento_fala_informal.txt
"""

import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

FONTES_FALADAS = ["CHILDES-PT", "C-ORAL-BRASIL"]
RANDOM_SEED = 42

# Recall de referência do leave-one-source-out GERAL (todas as fontes do
# dataset), lido do relatório de scripts/exploratorio/ablacao_leave_one_source_out.py
# (antes fixo no código com os valores da v0.1.0: CHILDES 0.1699, C-ORAL 0.1502).
def _recall_loso_geral(fonte: str, path: str = "outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out.txt"):
    import re
    m = re.search(rf"{re.escape(fonte)}\s*: recall ([0-9.]+) .*EXCLUÍDA DO TREINO", Path(path).read_text())
    return float(m.group(1)) if m else float("nan")


RECALL_CHILDES_REF_GERAL = _recall_loso_geral("CHILDES-PT")
RECALL_CORAL_REF_GERAL = _recall_loso_geral("C-ORAL-BRASIL")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def treinar(train_subset: pd.DataFrame, ngram_range: tuple, max_features):
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(train_subset["text_model"].astype(str))
    y_train = train_subset["underage"].astype(int)
    clf = MultinomialNB()
    clf.fit(X_train, y_train)
    return vectorizer, clf


def avaliar_por_fonte(vectorizer, clf, val: pd.DataFrame, lines: list) -> dict:
    X_val = vectorizer.transform(val["text_model"].astype(str))
    y_val = val["underage"].astype(int)
    pred = clf.predict(X_val)

    acc_geral = accuracy_score(y_val, pred)
    f1_geral = f1_score(y_val, pred, average="macro")
    lines.append(f"  Geral (2 fontes faladas) — Acurácia: {acc_geral:.4f}  |  F1 macro: {f1_geral:.4f}")

    val = val.copy()
    val["previsto"] = pred
    val["acertou"] = val["previsto"].values == y_val.values

    recalls = {}
    for fonte in FONTES_FALADAS:
        subset = val[val["source"] == fonte]
        if subset.empty:
            continue
        recall = subset["acertou"].mean()
        recalls[fonte] = (recall, len(subset))
        lines.append(f"    {fonte:22s}: recall {recall:.4f}  (n={len(subset):,})")

    return recalls


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    max_features = cfg["max_features"]

    report_lines = [
        "Experimento: fala informal (CHILDES-PT + C-ORAL-BRASIL) isolada da escrita",
        f"ngram_range={ngram_range}, max_features={max_features}",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)

    train_falada = train[train["source"].isin(FONTES_FALADAS)]
    val_falada = val[val["source"].isin(FONTES_FALADAS)]
    print(f"  treino (só fala): {len(train_falada):,} | val (só fala): {len(val_falada):,}")
    report_lines.append(f"treino (só fala): {len(train_falada):,} | val (só fala): {len(val_falada):,}")

    # ---- Config 1: treina SÓ em C-ORAL-BRASIL, testa em CHILDES-PT (nunca visto) ----
    # AVISO: desbalanceado (98,1% maior) — ver docstring. Mantido só como registro.
    titulo = "\n=== TREINADO SÓ EM C-ORAL-BRASIL, SEM BALANCEAR (CHILDES-PT nunca visto) ==="
    print(titulo)
    report_lines.append(titulo)
    coral_only = train_falada[train_falada["source"] == "C-ORAL-BRASIL"]
    n_menor_coral = int(coral_only["underage"].sum())
    n_maior_coral = len(coral_only) - n_menor_coral
    print(f"  treino: {len(coral_only):,} linhas (100% C-ORAL-BRASIL) — "
          f"{n_maior_coral:,} maior ({n_maior_coral/len(coral_only)*100:.1f}%) vs {n_menor_coral:,} menor")
    report_lines.append(f"  treino: {len(coral_only):,} linhas (100% C-ORAL-BRASIL) — "
                         f"{n_maior_coral:,} maior ({n_maior_coral/len(coral_only)*100:.1f}%) vs {n_menor_coral:,} menor "
                         f"— DESBALANCEADO, ver docstring")
    vec, clf = treinar(coral_only, ngram_range, max_features)
    recalls_coral_only = avaliar_por_fonte(vec, clf, val_falada, report_lines)
    for line in report_lines[-4:]:
        print(line)

    # ---- Config 1b: igual à 1, mas com o "maior" undersampled até igualar
    # ao "menor" (285) — isola o efeito de modalidade do de desbalanceamento ----
    titulo = "\n=== TREINADO SÓ EM C-ORAL-BRASIL, BALANCEADO (undersampling) ==="
    print(titulo)
    report_lines.append(titulo)
    coral_menor = coral_only[coral_only["underage"]]
    coral_maior_amostrado = coral_only[~coral_only["underage"]].sample(
        n=len(coral_menor), random_state=RANDOM_SEED
    )
    coral_balanceado = pd.concat([coral_menor, coral_maior_amostrado], ignore_index=True)
    print(f"  treino: {len(coral_balanceado):,} linhas ({len(coral_menor):,} menor + {len(coral_maior_amostrado):,} maior, 50/50)")
    report_lines.append(f"  treino: {len(coral_balanceado):,} linhas ({len(coral_menor):,} menor + {len(coral_maior_amostrado):,} maior, 50/50)")
    vec, clf = treinar(coral_balanceado, ngram_range, max_features)
    recalls_coral_balanceado = avaliar_por_fonte(vec, clf, val_falada, report_lines)
    for line in report_lines[-4:]:
        print(line)

    # ---- Config 2: treina nas duas fontes faladas combinadas ----
    titulo = "\n=== TREINADO NAS DUAS FONTES FALADAS (CHILDES-PT + C-ORAL-BRASIL) ==="
    print(titulo)
    report_lines.append(titulo)
    print(f"  treino: {len(train_falada):,} linhas")
    report_lines.append(f"  treino: {len(train_falada):,} linhas")
    vec, clf = treinar(train_falada, ngram_range, max_features)
    recalls_combinado = avaliar_por_fonte(vec, clf, val_falada, report_lines)
    for line in report_lines[-3:]:
        print(line)

    # ---- Interpretação ----
    recall_childes_coral_only = recalls_coral_only.get("CHILDES-PT", (float("nan"), 0))[0]
    recall_childes_coral_balanceado = recalls_coral_balanceado.get("CHILDES-PT", (float("nan"), 0))[0]
    recall_childes_combinado = recalls_combinado.get("CHILDES-PT", (float("nan"), 0))[0]

    interpretacao = ["\n=== INTERPRETAÇÃO ===", ""]
    interpretacao.append(
        f"Recall do CHILDES-PT (nunca visto no treino), C-ORAL-BRASIL sem balancear "
        f"(98,1% maior — desbalanceado, só registro): {recall_childes_coral_only:.4f}"
    )
    interpretacao.append(
        f"Recall do CHILDES-PT, C-ORAL-BRASIL BALANCEADO (50/50) — número válido "
        f"pra comparar: {recall_childes_coral_balanceado:.4f}"
    )
    interpretacao.append(
        f"Recall do CHILDES-PT no leave-one-source-out GERAL (excluído, mas as\n"
        f"outras fontes no treino incluem as escritas): {RECALL_CHILDES_REF_GERAL:.4f}"
    )
    delta = recall_childes_coral_balanceado - RECALL_CHILDES_REF_GERAL
    if abs(delta) < 0.05:
        leitura = (
            "Praticamente igual — restringir a fontes FALADAS não muda a generalização.\n"
            "Isso reforça que o confundimento não é sobre modalidade (falado vs. escrito),\n"
            "é sobre FONTE especificamente: mesmo controlando por modalidade, o modelo\n"
            "ainda não reconhece um estilo de fala que nunca viu rotulado."
        )
    elif delta > 0:
        leitura = (
            f"MELHOROU (delta {delta:+.4f}) — controlar por modalidade (só fala, sem\n"
            "distração de vocabulário escrito) ajudou o modelo a generalizar melhor\n"
            "pra fala infantil a partir de fala adulta. Evidência (ainda que numa\n"
            "amostra pequena) de que parte do confundimento vem de MISTURAR fala e\n"
            "escrita no treino, não só de fonte-a-fonte."
        )
    else:
        leitura = (
            f"PIOROU (delta {delta:+.4f}) — controlar por modalidade não ajudou; sem\n"
            "as fontes escritas o modelo tem menos dado geral e generaliza pior, não\n"
            "melhor. Reforça que o problema não tem solução fácil por reagrupar fontes\n"
            "por modalidade."
        )
    interpretacao.append(f"\nDelta: {delta:+.4f}\n\n{leitura}")

    interpretacao.append(
        f"\nControle (referência do que é possível nessa fatia do dataset): treinando\n"
        f"nas DUAS fontes faladas juntas, a recall do CHILDES-PT sobe pra "
        f"{recall_childes_combinado:.4f} — mostra que o teto de generalização quando\n"
        f"as duas fontes faladas se ajudam mutuamente (não é o mesmo teste, já que\n"
        f"aqui CHILDES-PT também está no treino)."
    )

    print("\n".join(interpretacao))
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/tfidf_naive_bayes/experimento_fala_informal.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
