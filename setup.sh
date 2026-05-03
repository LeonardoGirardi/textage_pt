#!/usr/bin/env bash
# setup.sh — Configura o ambiente TextAge-PT do zero

set -e
echo "🔧 Configurando ambiente TextAge-PT..."

# 1. Cria e ativa ambiente virtual
python3 -m venv .venv
source .venv/bin/activate
echo "✅ Ambiente virtual criado em .venv/"

# 2. Instala dependências base (sem torch, que é pesado)
pip install --upgrade pip
pip install pandas numpy pyarrow nltk spacy regex unidecode langdetect \
            requests beautifulsoup4 lxml \
            scikit-learn \
            matplotlib seaborn wordcloud plotly \
            jupyter ipykernel tqdm python-dotenv pyyaml \
            pylangacq youtube-transcript-api

# 3. Modelo de linguagem spaCy PT
python -m spacy download pt_core_news_sm

# 4. NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

echo ""
echo "✅ Ambiente configurado!"
echo ""
echo "📋 PRÓXIMOS PASSOS:"
echo ""
echo "1. Ativar ambiente:    source .venv/bin/activate"
echo ""

