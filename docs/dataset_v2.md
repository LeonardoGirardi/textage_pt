# Dataset oficial v0.2.0 (24/09/2026)

Nesta versão entram três fontes novas, testadas antes em memória (`docs/teste_cada_fonte_nova.md`). Também
passam a valer tetos por fonte × classe e um split estratificado por fonte. A versão anterior (v0.1.0, com 6
fontes) está guardada em:

- `data/final_v1_6fontes/`: dataset e splits;
- `outputs/results_v1_6fontes/`: resultados de todos os experimentos feitos sobre a v1;
- `outputs/plots_v1_6fontes/`: gráficos da v1.

## O que mudou no pipeline

| Arquivo | Mudança |
|---|---|
| `configs/config.yaml` | Fontes `olimpiada` (só Poema, Memórias e Crônica), `peul_censo1980` e `sp2010`; bloco `source_caps`; `split.stratify_by_source: true`; versão 0.2.0 |
| `src/exploration/build_and_explore.py` | Carrega **só as fontes listadas no config**. Antes lia todo `data/processed/*.csv`, e com isso o MuPe e o NURC-Recife entrariam sem ninguém decidir. Também aplica o filtro de categorias da Olimpíada e os tetos por fonte × classe depois da limpeza |
| `src/modeling/split_data.py` | Estratifica o split por **fonte × classe**. Antes estratificava só por classe. O relatório agora mostra menor/total por fonte em cada partição |
| `scripts/avaliar_dataset_oficial.py` | Novo. Avalia qualquer versão com o mesmo protocolo: F1 na validação e no teste, acerto por fonte no teste e LOSO de todas as fontes |

## Composição

O total é de 128.790 textos: 64.729 menores (50,3%) e 64.061 maiores.

| Fonte | Maior | Menor | Modalidade | Referência de idade |
|---|---|---|---|---|
| B2W-Reviews | 30.000 (teto) | 354 | escrita | idade por avaliador |
| CHILDES-PT | 0 | 20.775 | fala | idade por sessão |
| PEUL-1980 | 9.000 (teto) | 10.045 | fala | idade exata por falante |
| Olimpíada | 0 | 14.116 | escrita | série pela categoria (5º EF–1º EM) |
| C-ORAL-BRASIL | 13.000 (teto) | 401 | fala | faixa etária por falante |
| Essay-BR | 0 | 10.000 (teto) | escrita | **presumida** (ensino médio) |
| SP2010 | 9.000 (teto) | 0 | fala | faixa etária por falante |
| Discurso &amp; Gramática | 3.061 | 4.757 | fala e escrita | idade exata por informante |
| Redações do 5º ano | 0 | 4.281 | escrita | série (5º ano) |

**Critério dos tetos (a revisar):** os tetos foram escolhidos para deixar fala e escrita perto de 50/50
dentro de cada classe:

- menor: ~31 mil de fala e ~29 mil de escrita;
- maior: ~31 mil de fala e 30 mil de escrita.

O critério foi uma escolha feita na montagem da v2, não um requisito do projeto. Para rever, basta mudar
`source_caps` no `configs/config.yaml` e rodar o build de novo (~2 min).

**Hipótese para um experimento à parte (fala × escrita):** o B2W é a única fonte de *escrita* adulta. Por
isso o LOSO dele pode medir sobretudo o salto de modalidade. Ainda não foi testado isoladamente.

## Split (70/15/15, agrupado e estratificado por fonte × classe)

- **treino:** 89.731 textos (50,1% menores);
- **validação:** 19.088 (50,4%);
- **teste:** 19.960 (51,0%).

Todas as fontes ficam perto de 70/15/15. O PEUL fica em 68/14/18, porque cada grupo é um falante inteiro,
com ~700 frases. **Nenhum grupo aparece em mais de uma partição.**

## Resultados: v1 × v2

Os números vêm de `scripts/avaliar_dataset_oficial.py`, com TF-IDF (50 mil features, n-gramas 1–2) e o split
salvo de cada versão, sem rebalancear. Os resultados estão em `outputs/results/dataset_oficial/` e os
gráficos, em `outputs/plots/dataset_oficial/`.

| Algoritmo | F1 teste v1 | F1 teste v2 | LOSO médio (6 originais) v1 | v2 |
|---|---|---|---|---|
| Naive Bayes | 0,888 | 0,814 | 0,235 | **0,416** |
| Regressão Logística | 0,901 | 0,821 | 0,302 | **0,466** |
| SVM linear | 0,902 | 0,819 | 0,369 | **0,502** |
| Random Forest | 0,883 | 0,808 | 0,232 | **0,425** |

Acerto por fonte no teste da v2 (SVM linear):

| CHILDES | Essay-BR | Redações | B2W | C-ORAL | D&amp;G | Olimpíada | PEUL | SP2010 |
|---|---|---|---|---|---|---|---|---|
| 0,91 | 0,95 | 0,94 | 0,96 | 0,77 | 0,61 | 0,88 | **0,56** | 0,75 |

## Leitura

1. **A generalização para fontes nunca vistas melhora em todos os algoritmos.** A média do LOSO nas 6 fontes
   originais sobe de 0,23–0,37 para 0,42–0,50. Isso confirma, no dataset oficial, o que os testes em memória
   indicavam.
2. **O F1 cai de ~0,90 para ~0,82, e a queda é esperada.** O teste ficou mais difícil. Agora ele inclui fontes
   onde a fonte não entrega a classe: no PEUL, crianças e adultos estão no mesmo gênero, e o SP2010 é fala
   adulta parecida com a do C-ORAL. Na v1, boa parte do F1 alto vinha de reconhecer a fonte.
3. **O PEUL (~0,55) e o D&amp;G (~0,61) são os resultados mais importantes para o artigo.** São as duas fontes
   em que menores e maiores foram registrados no mesmo gênero e nas mesmas condições. Nelas, o TF-IDF fica
   perto do acaso. Quando a fonte e o gênero são mantidos constantes, sobra pouco sinal de idade no
   vocabulário. É a medida mais direta da tarefa "idade", sem o atalho da fonte.

## Experimentos do relatório rodados de novo na v2 (24/09/2026)

Todos os experimentos das seções 6.1–6.16 do relatório rodaram de novo sobre a v2. O transformer (6.17) fica
para depois. Os scripts agora usam a lista única de fontes de `src/fontes.py`, com as 9 fontes da v2. Os
resultados da v1 continuam em `outputs/results_v1_6fontes/` e os gráficos novos estão em `outputs/plots/`.

| Experimento | v1 | v2 | Leitura |
|---|---|---|---|
| 4 algoritmos (F1 val / LOSO médio) | 0,89–0,91 / 0,23–0,37 | 0,82–0,83 / 0,43–0,50 | generalização melhor em todos |
| Sem Essay-BR, corte no B2W (SVM, LOSO) | 0,42 → 0,49 | 0,52 → 0,53 | **o Essay-BR deixou de atrapalhar** |
| Redução gradual do Essay-BR (SVM) | sobe com menos Essay-BR | estável (~0,52) | idem |
| Stopwords (SVM, LOSO original → sem stopwords) | 0,37 → 0,36 | 0,50 → 0,48 | igual à v1: tirar stopwords não ajuda |
| Só stopwords (F1) | 0,80 | 0,71 | palavras funcionais ainda identificam a fonte |
| Remover termos de fonte (SVM, 0% → 90%) | LOSO 0,37 → 0,16 | LOSO 0,50 → 0,26 | igual à v1: tirar termos de fonte nunca melhora o LOSO |
| max_features (NB, LOSO) | cai com vocabulário maior | 0,45 (≤20 mil) → 0,43 (50 mil) → 0,37 (200 mil) | igual à v1 |
| D&amp;G, idade dentro da fonte (NB, acurácia / referência) | 0,55 / 0,52 | 0,64 / 0,62 | ~2 pontos acima de chutar a classe majoritária |
| Atributos + Random Forest, LOSO por fonte | 0,02–0,51 | 0,05–0,76 | Essay-BR 0,02 → 0,58; C-ORAL 0,07 → 0,51 |

## Pendências

- **Transformers** (BERTimbau e mDeBERTa): rodar na v2 e medir o acerto no PEUL e no D&amp;G. Esse é o teste
  que diz se o transformer capta idade e não só a fonte.
- **Relatório em PDF e artigo:** foram escritos sobre a v1. O gerador do PDF mistura resultados da v1 (os
  experimentos em `outputs/results/`) com a composição da v2 (gráficos do dataset e relatório de limpeza).
  Antes de regenerar o PDF, é preciso decidir se ele vai descrever a v1 ou a v2.
- **`data/variantes/`** foi exportado a partir da v1. A referência agora é a v2 oficial (`data/final/`).
- **Experimentos antigos** (stopwords, vocabulário compartilhado, remoção de termos de fonte etc.): continuam
  com os resultados da v1 e só mudam se forem rodados de novo.

## Reproduzir

```bash
python src/exploration/build_and_explore.py   # ~2 min (spaCy é a etapa mais lenta)
python src/modeling/split_data.py
python scripts/avaliar_dataset_oficial.py      # v2 (~8 min)
python scripts/avaliar_dataset_oficial.py --dados data/final_v1_6fontes --nome v1_6fontes
python scripts/gerar_graficos.py
```
