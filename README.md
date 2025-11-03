# 🚦 traficoGT · Streamlit Dashboard (v2)

Mejoras clave vs v1:
- **Fix TF-IDF**: min_df=1, limpieza de texto, límites para K, mensajes de error claros.
- **Carga JSONL UTF-16** (como en Lab 6) además de TXT/CSV.
- **Comunidades (greedy modularity)** y subgrafo por comunidad.
- Grafo, centralidad, hashtags, menciones, sentimiento, tabla, linked brushing y predicción horaria.

## Ejecutar
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

