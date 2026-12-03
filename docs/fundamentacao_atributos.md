# Notas de metodologia: fundamentação dos atributos e das decisões

Registro da fundamentação de cada atributo e de cada decisão metodológica:
de onde saiu a ideia, o que tem embasamento na literatura, o que é
heurística (e até que ponto) e os erros encontrados e corrigidos ao longo
do caminho. Serve de base para as seções de metodologia, resultados e
limitações do artigo, e para auditar qualquer escolha depois.

A primeira revisão completa é de 13/08/2026, numa auditoria conduzida com um
critério único: não adotar nenhum atributo ou decisão sem embasamento na
literatura.

---

## 1. Limpeza (`src/cleaning/clean_text.py`)

Não precisa de citação externa — é a implementação direta da seção 6.3 do
próprio artigo (metodologia já escrita, baseada no TextAge original). A
única decisão que teve embasamento "empírico próprio" em vez de literatura
foi desativar o filtro de idioma: auditoria manual de 200 entradas
descartadas não achou nenhuma genuinamente não-português — decisão
documentada com justificativa no `config.yaml`.

## 2. Split treino/val/teste (`src/modeling/split_data.py`)

Split agrupado por `group_id` (autor/documento/sessão) + estratificado por
classe. Não é uma técnica "de artigo" no sentido de precisar citar um paper
específico — é prática padrão pra evitar vazamento de dados quando várias
linhas vêm do mesmo autor/documento. Mas dá pra fortalecer citando:

- **Kapoor & Narayanan (2023)**, "Leakage and the Reproducibility Crisis in
  ML-based Science", *Patterns* (Cell Press) — paper de referência sobre
  como vazamento de dados (inclusive por não agrupar por origem) é uma das
  causas mais comuns de resultados não-reproduzíveis em ciência baseada em
  ML. Bom pra justificar a escolha na seção de metodologia.

## 3. Avaliação de atributos (`src/features/evaluate_features.py`)

A ideia (correlação com idade real dentro de cada fonte + matriz de
correlação feature×feature pra achar redundância) vem do objetivo, acertado
com o orientador, de levantar o máximo de atributos e avaliar quais servem.
Não é uma técnica exótica — é a abordagem clássica de seleção de atributos
por filtro (correlação com o alvo + eliminação de redundância). Citação de
referência, se quiser formalizar:

- **Guyon & Elisseeff (2003)**, "An Introduction to Variable and Feature
  Selection", *JMLR* — paper clássico e muito citado da área, cobre
  exatamente esses dois princípios (relevância individual + redundância
  entre atributos).

## 4. Atributos de estilo/superfície (`extract_style_features`)

`uppercase_ratio`, `is_all_caps`, `exclamation_rate`, `question_rate`,
`elongation_count`, `laughter_marker`, `emoji_count`.

A ideia original veio de "características de superfície" citadas de forma
genérica via rangel:2013 (PAN). Na auditoria de hoje achei citação bem mais
específica e direta:

- **Peersman et al. (2011)**, "Predicting Age and Gender in Online Social
  Networks" — e **Nguyen et al. (2011/2013)** sobre predição de idade em
  texto de redes sociais: achado direto de que pessoas mais jovens usam
  mais alongamento de caracteres ("muitooooo"), mais maiúsculas, palavras
  mais curtas, mais gírias/acrônimos de internet. Bate exatamente com
  `elongation_count`, `uppercase_ratio`/`is_all_caps`.
- `emoji_count`: mesmo veio (Peersman/Nguyen tratam emoji/emoticon
  explicitamente como marcador de idade).
- `laughter_marker` ("kkk"/"rs"/"haha"): esse eu não achei citação
  acadêmica peer-reviewed específica. É um fenômeno bem documentado
  culturalmente como marcador geracional em português (matérias de
  imprensa, ex. Techtudo 2025, sobre "kkk" vs "rs" vs emoji por idade), mas
  não uma referência de paper. Vale manter o atributo (é barato e
  linguisticamente motivado), só não dá pra citar como se fosse
  literatura acadêmica — é heurística com respaldo cultural/observacional,
  não uma replicação de estudo.

## 5. Atributos de conteúdo/estrutura (`extract_content_features`)

**Bem fundamentados, sem pendência:**
- `n_chars`, `n_words`, `n_sentences`, `avg_word_length`,
  `avg_sentence_length` — métricas clássicas de legibilidade (DuBay 2004,
  "The Principles of Readability" — referência padrão da área).
- `type_token_ratio`, `hapax_ratio` — diversidade lexical, uso clássico em
  linguística (Templin 1957 e sucessores).
- `first/second/third_person_ratio` — Pennebaker & Stone (2003), *Words of
  Wisdom: Language Use Over the Life Span*, JPSP 85(2):291-301. Confirmei o
  achado exato do paper: com o aumento da idade, MENOS autorreferência,
  MAIS afeto positivo, MAIS verbos no futuro e MENOS no passado. É a base
  também do teste de tempo verbal (item 6 abaixo).
- `article_ratio`, `preposition_ratio`, `conjunction_ratio` — Schler et al.
  (2006), *Effects of Age and Gender on Blogging* (AAAI Spring Symposium):
  confirmei que o paper usa exatamente essas categorias de palavra
  funcional pra diferenciar idade/gênero em blogs.
- `negation_ratio` — categoria real do esquema LIWC (não o léxico
  proprietário, só a categoria conceitual "Negations", documentada em
  Tausczik & Pennebaker 2010, "The Psychological Meaning of Words: LIWC
  and Computerized Text Analysis Methods").
- `oov_rate` — categoria de atributo de estilo usada nas shared tasks do
  PAN (Rangel et al., já citado no artigo), calculado via `pyspellchecker`.
- `sentiment_polarity_mean`/`sentiment_coverage_ratio` — OpLexicon v3.0,
  **Souza & Vieira (2012)**, "Sentiment Analysis on Twitter Data for
  Portuguese Language", PROPOR — citação e venue conferidos, corretos.

**Reforçadas hoje (citação estava vaga demais):**
- `intensifier_ratio`, `comma_rate`, `semicolon_colon_rate` — antes só
  "esquema conceitual do LIWC". Achei moldura teórica melhor:
  **Biber (1988)**, *Variation Across Speech and Writing* — a análise
  multidimensional de Biber trata explicitamente amplifiers/intensificadores
  e pontuação como marcadores de variação de registro (fala vs. escrita,
  formal vs. informal). Muito mais sólido e não-proprietário (diferente do
  LIWC).
- `long_word_ratio` — não tinha citação nenhuma, só "proxy grosseiro de
  complexidade lexical". Na verdade é essencialmente o componente central
  do **Índice Gunning Fog** (Gunning, 1952) — porcentagem de palavras
  longas/complexas como proxy de dificuldade. Índice clássico, 91% de
  precisão no benchmark citado nas notas de leiturabilidade da UFRGS.

**Corrigido (bug real):**
- `flesch_reading_ease_pt` — intercepto errado (206.835, do Flesch original
  em inglês) trocado por 248.835 (adaptação real de **Martins, Ghiraldelo,
  Nunes & Oliveira Jr., 1996**, ICMC-USP São Carlos). Fórmula confirmada em
  duas fontes que citam o paper original diretamente. As inclinações (1.015
  e 84.6) já estavam certas. Corrigido em `extract_features.py` no dia
  13/08/2026.
- `flesch_kincaid_grade_pt` — não achei evidência de que Martins et al.
  tenham recalibrado esse índice separadamente (as fontes mostram só a
  fórmula original em inglês pra esse: `0.39×asl + 11.8×aspw - 15.59`). Fica
  como está, mas o rótulo "adaptado ao português" nesse caso é menos preciso
  do que no de Facilidade de Leitura — vale mencionar como limitação se for
  citado no artigo.

**Heurística fraca, mantida mas com expectativa baixa:**
- `diminutive_ratio` — a ideia é linguisticamente razoável (diminutivo é
  marcador de registro informal/afetivo/infantil em português, isso é bem
  estabelecido em morfologia do PT), mas não achei nenhum estudo
  quantitativo ligando frequência de diminutivo à idade do autor
  especificamente. É heurística, não replicação de achado. Bate com o
  resultado empírico (`evaluate_features.py`): correlação com idade real
  quase nula nas duas fontes testáveis (CHILDES r=0,024; B2W r=-0,027) —
  o dado concorda com o embasamento fraco. Não é caso de remover agora
  (é barato, já está calculado), mas não deveria entrar no artigo como se
  tivesse o mesmo status dos outros.

**Alternativa mais forte que existe mas não foi adotada:**
- Toda a família de legibilidade (`avg_syllables_per_word`,
  `flesch_reading_ease_pt`, `flesch_kincaid_grade_pt`) é uma aproximação
  caseira. Existe ferramenta MUITO mais validada pra português:
  **Coh-Metrix-Port** (Scarton & Aluísio, PROPOR 2010) e seu sucessor
  **NILC-Metrix** (Leal et al. 2023, *Language Resources and Evaluation*) —
  200 métricas psicolinguísticas. No benchmark de simplificação textual
  citado no paper: Flesch puro = 82,5% de acurácia, Coh-Metrix-Port = 92%,
  as duas combinadas = 93%. Não integrado por custo de setup (roda via
  Docker + PostgreSQL) — decisão consciente de não usar agora dado o prazo
  do TCC, mas é o tipo de coisa que vale citar na seção de limitações: "um
  índice de legibilidade mais robusto e validado para o português existe
  (Coh-Metrix-Port/NILC-Metrix), mas não foi adotado neste trabalho por
  restrição de tempo/infraestrutura".

## 6. Atributos de POS e tempo verbal via spaCy (`extract_pos_features`)

`noun_ratio`, `verb_ratio`, `adj_ratio`, `adv_ratio` — proporções de classe
gramatical como marcador de registro, dentro da mesma moldura de **Biber
(1988)** citada acima (a MD Analysis dele usa razões de POS extensivamente)
e também presente em trabalhos de profiling baseados em n-gramas de POS
(linha de rangel:2013/PAN).

`past_tense_ratio`, `present_tense_ratio`, `future_tense_ratio` — direto do
achado de **Pennebaker & Stone (2003)**: mais futuro / menos passado com o
aumento da idade. Isso foi pedido explícito do orientador e tratado como
hipótese a testar, não premissa.

**Nuance importante que só ficou clara depois de rodar `evaluate_features.py`
e olhar os números com calma**: o teste justo da hipótese do Pennebaker é
dentro do **B2W-Reviews** (18-110 anos — a mesma faixa etária adulta que o
estudo original do Pennebaker usa), não do CHILDES-PT. No B2W,
`future_tense_ratio` e `past_tense_ratio` deram correlação com idade real
praticamente nula (r=0,008 e r=-0,032) — a hipótese não se sustentou nos
nossos dados, dentro da população em que ela deveria valer.

Já o `past_tense_ratio` alto encontrado dentro do CHILDES-PT (r=0,255,
crianças de 0-9 anos ficando mais "no passado" conforme crescem) é OUTRA
coisa — não tem relação com o achado do Pennebaker. É aquisição de
morfologia verbal na infância (uso do passado é uma habilidade que se
desenvolve progressivamente, bem documentado na literatura de aquisição de
linguagem, ex. os estágios de desenvolvimento morfológico de Brown 1973).
Eu estava tratando os dois achados (CHILDES e B2W) como se fossem a mesma
pergunta sendo respondida duas vezes — não são. São duas hipóteses
diferentes, sobre duas populações diferentes, que só coincidem por usarem o
mesmo atributo (`past_tense_ratio`). Isso precisa ficar claro e separado no
texto do artigo.

## 7. Changelog de bugs corrigidos

- **13/08/2026** — `flesch_reading_ease_pt`: intercepto 206.835 → 248.835
  (ver item 5 acima). Confirmado na fonte antes de corrigir, seguindo o
  critério de não mudar uma fórmula sem conferir a referência.

## 8. Pendências / decisões em aberto

- Reforçar as citações no docstring/comentários de `extract_features.py`
  pros itens listados acima como "reforçadas hoje" (Biber 1988, Gunning
  1952, Peersman/Nguyen) — ainda não propaguei pro código, só documentei
  aqui.
- Decidir se `diminutive_ratio` e `laughter_marker` entram no artigo com a
  ressalva de "heurística exploratória" ou se ficam só como atributos
  calculados mas não destacados nos resultados.
- Decidir se vale citar Coh-Metrix-Port/NILC-Metrix na seção de limitações
  do artigo (recomendo que sim — mostra que a limitação é conhecida e a
  escolha foi consciente, não desconhecimento).
- Propagar as citações de Kapoor & Narayanan (2023) e Guyon & Elisseeff
  (2003) pros comentários de `split_data.py` e `evaluate_features.py`
  respectivamente.
