# TextAge-PT — Classificação de Menoridade a partir de Texto em Português Brasileiro

Repositório do trabalho de conclusão de curso que integra e avalia um conjunto
de dados em português brasileiro para classificar se o autor de um texto é
menor de 18 anos. O conjunto reúne **82.922 entradas de oito fontes públicas**,
entre texto escrito e transcrições de fala, com classes balanceadas. A
avaliação cobre atributos TF-IDF e linguísticos em quatro algoritmos clássicos
e o BERTimbau, sob dois protocolos: treino com todas as fontes e
*leave-one-source-out* (LOSO).

**Artigo completo:** [`docs/artigo/artigo.pdf`](docs/artigo/artigo.pdf) ·
**Conjunto de dados publicado:** [Class-Etaria-PT-BR](https://github.com/LeonardoGirardi/Class-Etaria-PT-BR)

---

## O principal achado

**O F1 macro com todas as fontes no treino não basta para afirmar que o modelo
aprendeu idade.**

Com todas as oito fontes no treino, o BERTimbau alcança **F1 macro de 0,79**.
O mesmo modelo, avaliado em uma fonte que não viu no treino, fica em **0,51**.
Nesse protocolo, as nove configurações testadas ficam numa faixa de **0,40 a
0,53** — contra um nível de acaso de 0,50. A melhor delas é o SVM linear sobre
TF-IDF, com 0,53.

A queda não é uniforme: ela se concentra exatamente onde o gênero textual
identifica a classe. Na Olimpíada (só menores), o acerto do BERTimbau cai de
0,93 para 0,18 quando a fonte sai do treino; no Discurso & Gramática, em que
menores e adultos produzem o mesmo gênero textual, cai apenas de 0,65 para
0,58. Treinado para prever a *fonte* de cada entrada entre as oito, o mesmo
TF-IDF com Naive Bayes chega a 0,553 de acurácia balanceada, contra 0,125 ao
acaso.

A leitura é que **os modelos aprendem gênero textual e fonte em vez de idade**.
Como cada fonte tende a concentrar uma das classes, qualquer pista de domínio
— vocabulário de avaliação de produto, marcações do formato CHAT, estrutura de
redação escolar, presença ou ausência de pontuação na transcrição — já resolve
a tarefa binária sem exigir nenhum sinal de idade. Os controles do artigo
reforçam isso: remover progressivamente os termos mais associados à fonte
derruba junto o F1 macro e a média LOSO, o que indica que, neste conjunto, os
sinais de idade e de fonte moram no mesmo vocabulário.

### Tabela 7 do artigo — desempenho dos classificadores

| Representação | Algoritmo | F1 validação | F1 teste | Média LOSO |
|---|---|---:|---:|---:|
| TF-IDF | Naive Bayes | 0,746 | 0,744 | 0,499 |
| TF-IDF | Regressão Logística | 0,754 | 0,746 | 0,489 |
| TF-IDF | SVM linear | 0,747 | 0,735 | **0,528** |
| TF-IDF | Random Forest | 0,738 | 0,723 | 0,428 |
| Atributos | Naive Bayes | 0,474 | 0,471 | 0,578 \* |
| Atributos | Regressão Logística | 0,669 | 0,660 | 0,399 |
| Atributos | SVM linear | 0,665 | 0,660 | 0,400 |
| Atributos | Random Forest | 0,744 | 0,720 | 0,422 |
| — | **BERTimbau** | **0,791** | **0,790** | 0,508 |

\* A média LOSO mais alta do Naive Bayes gaussiano sobre atributos não
reflete generalização: o modelo classifica 87% da validação como de menores, e
cinco das oito fontes são de menores ou têm maioria de menores.

![F1 macro na validação e média LOSO, por modelo](docs/artigo/figuras/fig_f1_loso.png)

*Figura 6 do artigo: F1 macro na validação, com todas as fontes no treino, e
média do acerto no protocolo leave-one-source-out. Nenhum modelo se afasta do
nível do acaso no segundo eixo.*

---

## Relação com o repositório Class-Etaria-PT-BR

São dois repositórios com papéis distintos:

| | Este repositório (`textage_pt`) | [`Class-Etaria-PT-BR`](https://github.com/LeonardoGirardi/Class-Etaria-PT-BR) |
|---|---|---|
| **O que é** | O processo de pesquisa | O conjunto de dados publicado |
| **Conteúdo** | Coletores, pipeline de limpeza, divisão, experimentos, artigo | Manifesto de hashes SHA-256 e código de reconstrução |
| **Para quem** | Quem quer auditar ou refazer o percurso, inclusive os caminhos que não deram certo | Quem quer usar o conjunto |

O conjunto **não é distribuído como texto**. Cada uma das oito fontes tem
licença e termos de uso próprios, definidos por quem a publicou, e por isso o
`Class-Etaria-PT-BR` distribui apenas um manifesto por SHA-256, a partir do
qual o conjunto é reconstruído localmente. Aqui, pelo mesmo motivo, `data/` é
gitignorado por inteiro e **nenhum texto das fontes está versionado**.

---

## Estrutura do repositório

```
configs/config.yaml         Configuração central: fontes, limpeza, tetos, split, modelos
src/
  collection/               Um coletor por fonte  -> data/processed/<fonte>.csv
  cleaning/clean_text.py    Limpeza de ruído e filtro de 3 a 100 tokens
  features/                 39 atributos linguísticos e a avaliação deles
  exploration/              Monta o conjunto a partir das fontes e explora
  modeling/                 Texto para o modelo, divisão 70/15/15, baseline, BERTimbau
  fontes.py                 Lista única das fontes, usada por todos os experimentos
  avaliacao.py              Funções de avaliação compartilhadas entre scripts
  tetos.py                  Tetos por fonte × classe e avaliação das configurações
scripts/
  artigo/                   Gera as Tabelas 7 a 11 e as Figuras 1 a 7 do artigo
  exploratorio/             Testes de fontes candidatas, Essay-BR, relatórios em PDF
docs/
  artigo/                   artigo.tex, artigo.pdf, referencias.bib, figuras/
  dataset_v2.md             Histórico das versões do conjunto, com os números
  fundamentacao_atributos.md  Notas de metodologia: a fundamentação de cada decisão
  teste_*.md                Relatos dos testes de fontes candidatas
notebooks/                  Fine-tuning do BERTimbau no Colab (GPU T4)
requirements.txt            Dependências com versões fixas
```

Não versionados (ver `.gitignore`): `data/` (textos das fontes), `outputs/`
(resultados e gráficos) e `.venv/`.

Os scripts de `scripts/exploratorio/` ficam no repositório de propósito: eles
documentam como o conjunto chegou à composição final, inclusive as fontes
testadas e descartadas e os testes que não entraram no artigo.

---

## Como reproduzir

### 0. Ambiente

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download pt_core_news_sm
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

Python 3.12 é a referência; o conjunto de dependências roda de 3.11 a 3.14. O
`scikit-learn` está fixado em 1.8.0, a versão do artigo: os quatro algoritmos
clássicos usam os valores padrão dessa versão, e trocá-la pode mudar os
números das Tabelas 7 a 11.

**Todos os comandos abaixo rodam a partir da raiz do repositório.**

### 1. Coleta

Um coletor por fonte, cada um lendo de `data/raw/` e gravando em
`data/processed/<fonte>.csv`. As URLs de origem estão em `configs/config.yaml`,
no bloco `sources`.

```bash
python src/collection/collect_childes_pt.py        # CHILDES-PT        (fala, menores)
python src/collection/collect_essays_5ano.py       # PROPOR 2024       (escrita, menores)
python src/collection/collect_olimpiada.py         # Olimpíada         (escrita, menores)
python src/collection/collect_b2w.py               # B2W-Reviews01     (escrita, mista)
python src/collection/collect_coral.py             # C-ORAL-BRASIL     (fala, mista)
python src/collection/collect_peul_censo1980.py    # PEUL-1980         (fala, mista)
python src/collection/collect_coraa_adultos.py     # SP2010            (fala, maiores)
python src/collection/collect_dg.py                # Discurso & Gramática (fala e escrita, mista)
```

`collect_essay_br.py` e `collect_mupe.py` também estão aqui: o Essay-BR saiu na
v0.3.0 por ter rótulo presumido, e o MuPe foi testado e não incorporado. Os
coletores ficam para que as decisões possam ser reexaminadas.

### 2 e 3. Limpeza e construção

A limpeza não é um passo separado: `build_and_explore.py` junta as fontes
listadas no config, chama `clean_dataframe` (ruído, duplicatas, filtro de 3 a
100 tokens reais pelo spaCy), rotula a menoridade, aplica os tetos por fonte ×
classe e extrai os 39 atributos linguísticos.

```bash
python src/exploration/build_and_explore.py
```

Saídas: `data/final/textage_pt.csv` (o conjunto publicado: `text`, `underage`,
`source`) e `data/final/textage_pt_prepared.parquet` (o mesmo, mais `group_id`
e os atributos, para a modelagem).

### 4. Divisão

```bash
python src/modeling/split_data.py
```

Divisão 70/15/15 **agrupada por `group_id`** (autor, informante ou sessão) e
estratificada por fonte × classe. O agrupamento é o que evita vazamento: todas
as entradas de um mesmo falante caem na mesma partição. Como os grupos têm
tamanhos muito diferentes, as proporções obtidas (69,5 / 14,7 / 15,8) são
reportadas pelo próprio script. Aqui também é gerada a coluna `text_model`,
o texto normalizado que alimenta os modelos.

```bash
python src/features/evaluate_features.py   # correlações dos atributos (diagnóstico)
```

### 5. Modelos

```bash
python src/modeling/train_baseline.py               # TF-IDF + Naive Bayes
python src/modeling/train_classifiers_features.py   # atributos + Random Forest

python scripts/exploratorio/check_gpu.py            # confirma a GPU antes
python src/modeling/train_transformer_local.py --completo    # BERTimbau
```

Sem GPU local, use [`notebooks/finetune_transformer_colab.ipynb`](notebooks/finetune_transformer_colab.ipynb)
(Colab, GPU T4).

### 6. Tabelas e figuras do artigo

```bash
python scripts/artigo/avaliar_dataset_oficial.py        # Tabelas 7 e 9  (~8 min)
python scripts/artigo/comparar_algoritmos_atributos.py  # Tabelas 7 e 9
python scripts/artigo/loso_transformer.py               # Tabelas 7, 9 e 11
python scripts/artigo/testar_tetos.py --seeds 42 1 2 3 4 --particao val   # Tabela 8
python scripts/artigo/testar_stopwords.py               # Tabela 10
python scripts/artigo/testar_max_features_tfidf.py      # Tabela 10
python scripts/artigo/testar_remover_termos_de_fonte.py # Tabela 10
python scripts/artigo/testar_ordem_palavras_embaralhada.py   # Tabela 10
python scripts/artigo/testar_tfidf_vocab_compartilhado.py    # Tabela 10
python scripts/artigo/experimento_b2w_idade_real.py     # Figura 7
python scripts/artigo/experimento_dg_idade_real.py      # Figura 7
python scripts/artigo/experimento_peul_idade_real.py    # Figura 7
python scripts/artigo/ic_idade_na_fonte.py              # Figura 7 (IC 95%)

python scripts/artigo/gerar_figuras_artigo.py           # Figuras 1 a 7, em PDF
```

Todas as etapas aleatórias usam a semente 42. A exceção é a comparação dos
tetos por fonte, repetida em cinco divisões, com as sementes 42, 1, 2, 3 e 4.

---

## Mapa: Tabela ou Figura do artigo → script → saída

Os scripts de `scripts/artigo/` gravam em `outputs/results/`; o
`gerar_figuras_artigo.py` lê de lá e escreve em `docs/artigo/figuras/`.

| Artigo | Script | Saída |
|---|---|---|
| **Tab. 7** Desempenho dos classificadores | `artigo/avaliar_dataset_oficial.py` (TF-IDF) | `outputs/results/dataset_oficial/v3.{txt,csv}` |
| | `artigo/comparar_algoritmos_atributos.py` (atributos) | `outputs/results/atributos_linguisticos/comparacao_algoritmos.{txt,csv}` |
| | `artigo/loso_transformer.py` (BERTimbau) | `outputs/results/transformer_<modelo>_normalizado/loso.{csv,txt}` |
| **Tab. 8** Configuração dos tetos | `artigo/testar_tetos.py --seeds 42 1 2 3 4 --particao val` | `outputs/results/tetos/tetos_seeds_val.{txt,csv}` |
| **Tab. 9** Associação entre fonte e classe | os três scripts da Tabela 7 (colunas Com / Sem) | as mesmas saídas |
| **Tab. 10** Controles sobre o vocabulário | `artigo/testar_stopwords.py` | `outputs/results/tfidf_stopwords/stopwords.{txt,csv}` |
| | `artigo/testar_max_features_tfidf.py` | `outputs/results/tfidf_naive_bayes/varredura_max_features.{txt,csv}` |
| | `artigo/testar_remover_termos_de_fonte.py` | `outputs/results/tfidf_naive_bayes/remover_termos_de_fonte.{txt,csv}` |
| | `artigo/testar_ordem_palavras_embaralhada.py` | `outputs/results/tfidf_naive_bayes/controle_ordem_palavras_embaralhada.txt` |
| | `artigo/testar_tfidf_vocab_compartilhado.py` | `outputs/results/tfidf_naive_bayes/controle_vocab_compartilhado.txt` |
| **Tab. 11** Convenções de transcrição | `artigo/loso_transformer.py` (texto original e normalizado) | `outputs/results/transformer_<modelo>[_normalizado]/loso.{csv,txt}` |
| **Fig. 1** Etapas da escolha das fontes | `artigo/gerar_figuras_artigo.py` | `docs/artigo/figuras/fig_fontes.{pdf,png}` |
| **Fig. 2** Composição por fonte e classe | `artigo/gerar_figuras_artigo.py` | `docs/artigo/figuras/fig_composicao.{pdf,png}` |
| **Fig. 3** Comprimento das entradas | `artigo/gerar_figuras_artigo.py` | `docs/artigo/figuras/fig_comprimento.{pdf,png}` |
| **Fig. 4** Atributos linguísticos por fonte | `artigo/gerar_figuras_artigo.py` | `docs/artigo/figuras/fig_atributos_fonte.{pdf,png}` |
| **Fig. 5** F1 e LOSO nas composições C2, C3 e final | `artigo/gerar_figuras_artigo.py` | `docs/artigo/figuras/fig_etapas_construcao.{pdf,png}` |
| **Fig. 6** F1 macro × média LOSO, por modelo | `artigo/gerar_figuras_artigo.py` | `docs/artigo/figuras/fig_f1_loso.{pdf,png}` |
| **Fig. 7** Idade dentro do mesmo gênero textual | `artigo/gerar_figuras_artigo.py` | `docs/artigo/figuras/fig_idade_na_fonte.{pdf,png}` |

Insumos das figuras, que precisam existir antes de rodar o
`gerar_figuras_artigo.py`:

| Figura | Lê de |
|---|---|
| Fig. 1 | nada: os metadados das etapas estão no próprio script |
| Fig. 2, 3 e 4 | `data/final/textage_pt_splits.csv` |
| Fig. 5 | `outputs/results/dataset_oficial/{v1_6fontes,v2,v3}.csv` — `avaliar_dataset_oficial.py` com `--dados` e `--nome` |
| Fig. 6 | as três saídas da Tabela 7 |
| Fig. 7 | `experimento_b2w_idade_real.py`, `experimento_dg_idade_real.py`, `experimento_peul_idade_real.py` e `ic_idade_na_fonte.py`, todos em `outputs/results/tfidf_naive_bayes/` |

---

## Linha do tempo das versões do conjunto

As composições C1, C2 e C3 são as da Tabela 2 do artigo; as datas vêm do
histórico do repositório e de [`docs/dataset_v2.md`](docs/dataset_v2.md).

| Versão | Data | Fontes | O que mudou |
|---|---|---:|---|
| **C1** | 03/05 – 08/09/2026 | 4 | Conjunto inicial: CHILDES-PT, Essay-BR e PROPOR 2024 (menores) e B2W-Reviews01 (maiores). A classe dos maiores vinha de uma fonte só |
| **C2** (v0.1.0) | 22/09/2026 | 6 | Entram C-ORAL-BRASIL (fala adulta) e Discurso & Gramática (fala e escrita dos mesmos informantes, nas duas classes). O *leave-one-source-out* expõe o confundimento fonte/classe |
| **C3** (v0.2.0) | 24/09/2026 | 9 | Cada fonte candidata é testada isoladamente; entram Olimpíada, PEUL-1980 e SP2010. Passam a valer tetos por fonte × classe e divisão estratificada por fonte. MuPe e NURC-Recife são testados e não incorporados |
| **Final** (v0.3.0) | 19/10/2026 | 8 | **Essay-BR sai**: o rótulo "menor" era presumido, sem idade por redação. Do **CHILDES-PT ficam só os corpora brasileiros** (o português europeu era ~76% da fonte e funcionava como atalho). As quatro fontes de maiores ficam com o mesmo teto, 9.600, o que equilibra as classes sem ponderação nos modelos |

O conjunto final tem **82.922 entradas**: 41.467 de menores (50,0%) e 41.455 de
maiores. O corte de menoridade é 18 anos, pelo ECA, e não os 13 anos do
TextAge original, que segue a COPPA norte-americana.

Tirar o Essay-BR e o português europeu do CHILDES **reduziu** o F1 macro e
**melhorou** a generalização — o Naive Bayes passou de 0,815 para 0,746 de F1 na
validação e de 0,428 para 0,499 na média LOSO. É o mesmo efeito observado ao
longo de C2 → C3 → final e registrado na Figura 5: cada vez que o conjunto
ficou mais difícil de resolver pela fonte, o F1 caiu e a generalização subiu.

---

## Citação

```bibtex
@mastersthesis{leal2026menoridade,
  author       = {Leonardo Girardi Leal},
  title        = {Classifica\c{c}\~ao de Menoridade a partir de Texto em
                  Portugu\^es Brasileiro: Constru\c{c}\~ao e Avalia\c{c}\~ao
                  de Conjunto de Dados},
  school       = {Instituto Federal do Paran\'a (IFPR), Campus Palmas},
  type         = {Trabalho de Conclus\~ao de Curso},
  address      = {Palmas, PR, Brasil},
  year         = {2026},
  note         = {Bacharelado em Sistemas de Informa\c{c}\~ao.
                  Orientador: Aldo Marcelo Paim}
}
```

## Licença

O código e a documentação deste repositório estão sob a licença MIT — ver
[`LICENSE`](LICENSE).

A licença **não cobre os textos das fontes originais**: cada fonte tem licença
e termos de uso próprios, definidos por quem a publicou. É por isso que nenhum
texto das fontes é versionado aqui e que o conjunto é distribuído por manifesto
de hashes, em [Class-Etaria-PT-BR](https://github.com/LeonardoGirardi/Class-Etaria-PT-BR).
Quem reconstrói o conjunto fica sujeito aos termos de cada fonte. Os léxicos
externos, os pacotes de `requirements.txt` e o template do SBC em
`docs/artigo/` também mantêm as suas próprias licenças.
