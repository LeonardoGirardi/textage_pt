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
| `scripts/artigo/avaliar_dataset_oficial.py` | Novo. Avalia qualquer versão com o mesmo protocolo: F1 na validação e no teste, acerto por fonte no teste e LOSO de todas as fontes |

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

**Teste dos tetos (`scripts/artigo/testar_tetos.py`, 24/09/2026):** o critério foi comparado com quatro
alternativas. O protocolo foi o seguinte:

- o split é feito uma vez, sobre os dados sem tetos;
- os tetos são aplicados dentro de cada partição;
- a avaliação usa TF-IDF + NB/LR/SVM;
- os resultados estão em `outputs/results/tetos/`.

Média dos 3 algoritmos:

| Config | Acerto médio por fonte (teste) | LOSO médio (9) | D&amp;G teste | PEUL teste | F1 teste |
|---|---|---|---|---|---|
| **A. v2 atual** | 0,815 | 0,471 | **0,620** | 0,561 | **0,820** |
| B. maior nivelado (~15,4 mil/fonte) | 0,820 | 0,485 | 0,592 | 0,559 | 0,791 |
| C. nivelado + Essay-BR 20 mil | 0,820 | 0,481 | 0,571 | 0,577 | 0,806 |
| D. nivelado + Essay-BR 5 mil | 0,817 | 0,489 | 0,596 | 0,550 | 0,782 |
| E. sem tetos (43% menores) | 0,812 | 0,467 | 0,545 | 0,594 | 0,828 |

- **Nivelar a classe maior (B–D) só troca o erro de lado:** melhora C-ORAL e SP2010 (+0,09 a +0,14 no LOSO)
  e piora CHILDES e Olimpíada (−0,05 a −0,09).
- **A diferença de 1–2 pontos na média não é conclusiva:** o teste usou um split só, sem medir variância.
  Por isso ele foi repetido com 5 splits (ver abaixo).
- **Sem tetos (E) é o pior** na média do LOSO e no D&amp;G.
- **Recomendação: manter A** (decisão tomada em 27/09, após o teste com 5 splits abaixo). Tem o melhor D&amp;G (idade dentro do mesmo gênero), o melhor CHILDES e o maior F1
  entre as configurações balanceadas.

**Teste dos tetos com 5 splits (`scripts/artigo/testar_tetos.py --seeds 42 1 2 3 4`, 27/09/2026):** o dataset é
montado uma vez, e o split e os sorteios dos tetos são refeitos em cada seed. A seed 42 reproduz exatamente
a tabela acima. Resultados em `outputs/results/tetos/tetos_seeds.*` e gráficos em `outputs/plots/tetos/*_seeds.png`.

Diferença para a A **no mesmo split** (média dos 3 algoritmos; entre parênteses, o mínimo e o máximo nos 5 splits):

| Config | LOSO médio (9) | D&amp;G teste | PEUL teste | F1 teste |
|---|---|---|---|---|
| B. maior nivelado | +0,010 (+0,009 a +0,014) | −0,024 (−0,035 a −0,013) | +0,005 (−0,006 a +0,015) | −0,026 |
| C. nivelado + Essay-BR 20 mil | +0,005 (+0,002 a +0,010) | −0,046 (−0,049 a −0,041) | +0,013 (−0,004 a +0,031) | −0,015 |
| D. nivelado + Essay-BR 5 mil | +0,013 (+0,009 a +0,018) | −0,014 (−0,025 a +0,003) | +0,002 (−0,011 a +0,011) | −0,033 |
| E. sem tetos | −0,009 (−0,015 a −0,004) | −0,079 (−0,087 a −0,073) | +0,035 (+0,013 a +0,058) | +0,007 |

- **As diferenças são pequenas, mas se repetem:** B, C e D ganham da A no LOSO médio em todos os 5 splits
  (+0,5 a +1,3 ponto). B, C e E perdem da A no D&amp;G em todos os splits (−2 a −8 pontos). D perde em média,
  mas ganha num dos splits.
- **O PEUL varia muito entre splits** (desvio ~0,02–0,03, com 45 falantes). Só a E se destaca nele (+0,035).
- **Nenhuma configuração é a melhor em tudo.** Nivelar a classe maior troca ~1 ponto de LOSO médio por
  ~1–5 pontos de D&amp;G.
- **A continua defensável.** Ela tem o melhor D&amp;G, que é a medida de idade sem o atalho da fonte. A
  alternativa mais forte é a D (melhor LOSO médio, perda no D&amp;G menor e não sistemática).
- **Decisão (27/09/2026): fica a A.** O ganho médio das outras configurações no LOSO (~1 ponto) é pequeno e
  custa D&amp;G. Os tetos da v0.2.0 em `configs/config.yaml` não mudam.

**Teste dos tetos na validação (`scripts/artigo/testar_tetos.py --seeds 42 1 2 3 4 --particao val`, 18/10/2026):** os
testes acima mediram F1, D&G e PEUL no **teste**, o que deixava o teste entrar na escolha dos tetos. Este teste
repete os mesmos 5 splits medindo essas métricas na **validação**. Os resultados estão em
`outputs/results/tetos/tetos_seeds_val.*`. Diferença para a A no mesmo split (média; mínimo e máximo):

| Config | LOSO médio (9) | D&G val | PEUL val | F1 val |
|---|---|---|---|---|
| B. maior nivelado | +0,010 (+0,009 a +0,014) | −0,023 (−0,037 a −0,015) | +0,026 (+0,010 a +0,041) | −0,022 |
| C. nivelado + Essay-BR 20 mil | +0,005 (+0,002 a +0,010) | −0,045 (−0,055 a −0,038) | +0,035 (−0,002 a +0,066) | −0,011 |
| D. nivelado + Essay-BR 5 mil | +0,013 (+0,009 a +0,018) | −0,012 (−0,021 a −0,004) | +0,021 (+0,010 a +0,037) | −0,030 |
| E. sem tetos | −0,009 (−0,015 a −0,004) | −0,082 (−0,098 a −0,073) | +0,063 (+0,014 a +0,101) | +0,011 |

- **A decisão não muda:** B, C e D ganham até ~1,3 ponto de LOSO médio e perdem F1 e D&G em todos os splits. E perde LOSO.
- **O PEUL vai no sentido contrário:** todas as alternativas sobem o PEUL na validação. O artigo usa o D&G como medida
  de idade no mesmo gênero na escolha dos tetos; o PEUL não entra nela.

**Hipótese para um experimento à parte (fala × escrita):** o B2W é a única fonte de *escrita* adulta. Por
isso o LOSO dele pode medir sobretudo o salto de modalidade. Testada na v0.3.0 (ver a seção da v0.3.0).

## Split (70/15/15, agrupado e estratificado por fonte × classe)

- **treino:** 89.731 textos (50,1% menores);
- **validação:** 19.088 (50,4%);
- **teste:** 19.960 (51,0%).

Todas as fontes ficam perto de 70/15/15. O PEUL fica em 68/14/18, porque cada grupo é um falante inteiro,
com ~700 frases. **Nenhum grupo aparece em mais de uma partição.**

## Resultados: v1 × v2

Os números vêm de `scripts/artigo/avaliar_dataset_oficial.py`, com TF-IDF (50 mil features, n-gramas 1–2) e o split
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

- **Transformer:** feito. Só o BERTimbau é avaliado (treinado na v2, com acerto no PEUL e no D&amp;G); o
  mDeBERTa ficou fora do escopo.
- **Relatório principal** (`relatorio_textage_pt.pdf`, `scripts/exploratorio/gerar_relatorio_pdf.py`): o texto descreve a
  v1, mas `outputs/results/` agora tem os resultados da v2 (os da v1 estão em `outputs/results_v1_6fontes/`).
  Antes de regenerar esse PDF, é preciso decidir se ele fica como registro da v1 ou passa a descrever a v2.
  A v2 já tem relatório próprio: `scripts/exploratorio/gerar_relatorio_v2_pdf.py` → `outputs/relatorio/relatorio_dataset_v2.pdf`.
- **Artigo** (`docs/artigo/artigo.tex`): feito. Reescrito para a v2 (9 fontes, 128.790 linhas), com
  Olimpíada, PEUL e SP2010, os tetos e os resultados da v2.
- **`data/variantes/`** foi exportado a partir da v1. A referência agora é a v2 oficial (`data/final/`).

## Reproduzir

```bash
python src/exploration/build_and_explore.py   # ~2 min (spaCy é a etapa mais lenta)
python src/modeling/split_data.py
python scripts/artigo/avaliar_dataset_oficial.py      # v2 (~8 min)
python scripts/artigo/avaliar_dataset_oficial.py --dados data/final_v1_6fontes --nome v1_6fontes
python scripts/exploratorio/gerar_graficos.py
```

## v0.3.0 (19/10/2026): sem Essay-BR e sem o português europeu do CHILDES

**O que mudou:**
- **Essay-BR fora** (`configs/config.yaml`; o coletor e o CSV processado continuam). A classe dele era presumida
  (redações do ensino médio, sem idade do autor).
- **CHILDES só com corpora brasileiros** (AlegreLong, AlegreX, Florianopolis). Santos, PereiraFreitas e CCF são
  de Portugal e eram ~76% do CHILDES da v0.2.0. O corpus vem do `@ID` de cada `.cha`
  (`src/collection/collect_childes_pt.py`). Sem o PT-PT, o corte de 27 mil saiu e os corpora brasileiros entram
  inteiros.
- **Tetos:** as 4 fontes de maiores com o mesmo teto, 9.600 (nível que iguala as classes).
- A v0.2.0 está em `data/final_v2_9fontes/`, com resultados e gráficos em `outputs/results_v2_9fontes/` e
  `outputs/plots_v2_9fontes/`.

**Escolha dos tetos (`scripts/exploratorio/testar_sem_essay_ptpt.py`, 5 splits, validação):** sem o Essay-BR e o PT-PT, o lado
menor cai para ~41 mil. Média de NB, RL e SVM:

| Config | F1 | LOSO médio (8 comuns) | D&G | PEUL |
|---|---|---|---|---|
| v0.2.0 (referência) | 0,827 | 0,490 | 0,605 | 0,574 |
| A. tetos da v0.2.0 (61/39) | 0,797 | 0,503 | 0,605 | 0,583 |
| A + pesos de classe | 0,796 | 0,554 | 0,628 | 0,585 |
| B. B2W em 7,4 mil (50/50) | 0,765 | 0,507 | 0,608 | 0,582 |
| **C. maiores nivelados em 9,6 mil (50/50)** | 0,767 | 0,506 | 0,613 | 0,588 |

- **Decisão: C.** Dataset publicado balanceado, sem precisar de pesos nos modelos. Em relação a A, ganha um pouco em
  D&G, PEUL e LOSO. Os pesos de classe teriam o melhor D&G, mas exigiriam explicar a ponderação em todos os modelos.
- **Sem o PT-PT, o CHILDES deixa de ser um atalho:** o acerto no CHILDES com ele no treino cai de 0,92 para 0,77–0,80,
  e o LOSO dele sobe de 0,42 para 0,52–0,54.

**Composição:** 82.922 entradas no split (41.455 maiores, 41.467 menores), 8 fontes. Split 69,5 / 14,7 / 15,8, com
classes perto de 50/50 em cada partição. O PEUL fica em 68/13,5/18 (grupos = falantes). Nenhum grupo em mais de uma
partição.

**Resultados (TF-IDF, `outputs/results/dataset_oficial/v3.*`):**

| Algoritmo | F1 val v2 | F1 val v3 | LOSO médio (todas) v2 | v3 |
|---|---|---|---|---|
| Naive Bayes | 0,815 | 0,746 | 0,428 | 0,499 |
| Regressão Logística | 0,828 | 0,754 | 0,476 | 0,489 |
| SVM linear | 0,824 | 0,747 | 0,503 | 0,528 |
| Random Forest | 0,817 | 0,738 | 0,445 | 0,428 |

Todos os experimentos do artigo foram rodados de novo na v0.3.0. O BERTimbau (texto original e normalizado,
treino completo e LOSO) roda no Python do Windows com ROCm.

**Hipótese fala × escrita (`scripts/exploratorio/experimento_modalidade_escrita.py`, 19/10/2026, validação, média de NB, RL e
SVM):** as três fontes só escritas avaliadas no LOSO normal, no LOSO subamostrado ao mesmo tamanho e num treino sem
nenhuma fonte só escrita (só fala e D&G).

| Fonte (classe) | Acerto LOSO | LOSO mesmo tamanho | Sem escrita exclusiva | % prevista menor (LOSO → sem escrita) |
|---|---|---|---|---|
| B2W (maior) | 0,511 | 0,491 | **0,912** | 49% → 6% |
| Olimpíada (menor) | 0,190 | 0,186 | 0,132 | 19% → 13% |
| Redações do 5º ano (menor) | 0,796 | 0,775 | 0,524 | 80% → 52% |

- **O B2W muda de lado com a composição do treino:** quando toda a escrita do treino é de menores (LOSO), metade do
  B2W vai para "menor"; sem escrita no treino, só 6%. O tamanho do treino não explica (controle ≈ LOSO).
- **Sem escrita no treino, toda a escrita tende a "maior":** a Olimpíada cai para 13% e as Redações para 52%. O
  modelo treinado em fala parece associar texto escrito a adulto (a fala de menores no treino é sobretudo infantil).
- **Há uma ordem compatível com a idade:** % prevista como menor Redações (52%) > Olimpíada (13%) > B2W (6%). É um
  indício fraco de sinal de idade entre as fontes escritas, misturado ao efeito da modalidade.
- **Leitura:** o acerto das fontes só escritas no LOSO depende de para que classe a escrita aponta no treino,
  o que é compatível com a hipótese de que o LOSO dessas fontes mede em boa parte a modalidade/gênero.
