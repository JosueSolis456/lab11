import streamlit as st, pandas as pd, numpy as np, plotly.express as px, plotly.graph_objects as go, altair as alt, networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, mean_squared_error, r2_score
from utils import load_any, build_mention_edges

st.set_page_config(page_title="traficoGT · Dashboard v2", page_icon="🚦", layout="wide")

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: 600;
        margin-top: 2rem;
        margin-bottom: 1rem;
        color: #667eea;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🚦 traficoGT · Dashboard Interactivo</h1>', unsafe_allow_html=True)
st.caption("📊 Análisis avanzado de tráfico en Guatemala con visualizaciones dinámicas y modelos predictivos")

with st.sidebar:
    st.markdown("### 📁 Carga de Datos")
    up = st.file_uploader("Sube tu archivo", type=["txt","csv","jsonl","ndjson"], help="Formatos: TXT, CSV, JSONL (UTF-8 o UTF-16)")
    
    st.divider()
    st.markdown("### ⚙️ Configuración")
    min_mentions = st.slider("🎯 Umbral de centralidad", 0, 20, 1, help="Grado mínimo para mostrar nodos en el grafo")
    k_topics = st.slider("📚 Número de tópicos", 2, 12, 6, help="Clusters para análisis de tópicos")
    
    st.divider()
    st.markdown("### 🎨 Apariencia")
    theme = st.radio("Tema visual", options=["dark","light"], index=0, help="Cambia el esquema de colores")
    
    st.divider()
    st.markdown("### 📈 Opciones de Gráficos")
    show_animations = st.checkbox("Animaciones", value=True, help="Activar transiciones animadas")
    chart_height = st.slider("Altura de gráficos", 300, 800, 500, step=50)
    
    st.divider()
    st.markdown("### 🎯 Seleccionar Visualizaciones")
    available_sections = [
        "📊 Métricas Principales",
        "📈 Análisis Temporal",
        "🎤 Top Menciones",
        "🏷️ Hashtags Populares",
        "🕸️ Red de Menciones",
        "😊 Análisis de Sentimiento",
        "📊 Datos Detallados",
        "🔗 Análisis Interactivo",
        "🤖 Modelos Predictivos"
    ]
    selected_sections = st.multiselect(
        "¿Qué secciones deseas ver?",
        options=available_sections,
        default=available_sections,
        help="Selecciona las visualizaciones que quieres mostrar"
    )

if up is None:
    st.info("⬅️ **Sube tu archivo en la barra lateral para comenzar el análisis**")
    st.stop()

df = load_any(up)

st.markdown("---")
st.markdown("### 📋 Vista Previa de Datos")
st.caption("Primeras 20 filas del dataset cargado para verificar la estructura de los datos")
col1, col2 = st.columns([3, 1])
with col1:
    st.dataframe(df.head(20), use_container_width=True, height=400)
with col2:
    st.info(f"**Filas totales:** {len(df)}\n\n**Columnas:** {len(df.columns)}")


if "📊 Métricas Principales" in selected_sections:
    st.markdown("---")
    st.markdown("### 📊 Métricas Principales")
    st.caption("Resumen estadístico del dataset: volumen de tweets, usuarios activos y engagement")
    total = len(df)
    users = df["user"].nunique(dropna=True)
    all_hashtags_kpi = [h for lst in df["hashtags"] if isinstance(lst, list) for h in lst]
    hashtags_total = len(set(all_hashtags_kpi))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📝 Total Tweets", f"{total:,}", delta=None)
    with col2:
        st.metric("👥 Usuarios Únicos", f"{users:,}" if users>0 else "0", delta=None)
    with col3:
        st.metric("🏷️ Hashtags Únicos", f"{hashtags_total:,}", delta=None)
    with col4:
        avg_len = df["text"].astype(str).str.len().mean()
        st.metric("📏 Long. Promedio", f"{avg_len:.0f} chars", delta=None)

st.markdown("---")
with st.expander("🔍 **Filtros Avanzados**", expanded=True):
    st.caption("Filtra los datos por fecha, sentimiento, hashtags o usuarios para análisis específicos")
    col1, col2 = st.columns(2)
    
    with col1:
        if df["date"].notna().any():
            dmin, dmax = pd.to_datetime(df["date"]).min(), pd.to_datetime(df["date"]).max()
            if pd.notna(dmin) and pd.notna(dmax) and dmin != dmax:
                date_range = st.slider("📅 Rango de fechas", min_value=dmin.to_pydatetime(), max_value=dmax.to_pydatetime(),
                                       value=(dmin.to_pydatetime(), dmax.to_pydatetime()))
            else:
                date_range = None
        else:
            date_range = None
        
        sent_opt = st.multiselect("😊 Sentimiento", options=["Negativo","Neutro","Positivo"], default=["Negativo","Neutro","Positivo"])
    
    with col2:
        all_hashtags = sorted(set(h for lst in df["hashtags"] for h in lst))
        hashtag_opt = st.multiselect("🏷️ Filtrar por hashtag", options=all_hashtags, default=[])
        
        all_users = sorted(set(df["user"].dropna().unique()))
        user_opt = st.multiselect("👤 Filtrar por usuario", options=all_users, default=[])

dff = df.copy()
if date_range:
    dff = dff[(dff["date"] >= pd.Timestamp(date_range[0])) & (dff["date"] <= pd.Timestamp(date_range[1]))]
dff = dff[dff["sentiment_label"].isin(sent_opt)]
if hashtag_opt:
    dff = dff[dff["hashtags"].apply(lambda hs: any(h in hs for h in hashtag_opt))]
if user_opt:
    dff = dff[dff["user"].isin(user_opt)]

template = "plotly_dark" if theme=="dark" else "plotly_white"

if "📈 Análisis Temporal" in selected_sections:
    st.markdown("---")
    st.markdown("### 📈 Análisis Temporal")
    st.caption("Evolución del volumen de tweets a lo largo del tiempo con suavizado de media móvil")
    if dff["date"].notna().any():
        col1, col2 = st.columns([3, 1])
        with col2:
            agg_opt = st.selectbox("⏱️ Granularidad", options=["Hora", "Día"], index=0)
        
        ts = dff.copy()
        ts["date"] = pd.to_datetime(ts["date"])
        if agg_opt == "Hora":
            ts["date_floor"] = ts["date"].dt.floor("H")
        else:
            ts["date_floor"] = ts["date"].dt.floor("D")
        timeline = ts.groupby("date_floor").size().reset_index(name="tweets")
        
        max_window = min(24, max(1, len(timeline)//2))
        window = st.slider("🔄 Ventana de suavizado", 1, max_window, 3)
        timeline["rolling"] = timeline["tweets"].rolling(window=window, min_periods=1).mean()

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=timeline["date_floor"], 
            y=timeline["tweets"], 
            name="Tweets", 
            marker_color="#667eea",
            opacity=0.7,
            hovertemplate="<b>%{x}</b><br>Tweets: %{y}<extra></extra>"
        ))
        fig.add_trace(go.Scatter(
            x=timeline["date_floor"], 
            y=timeline["rolling"], 
            mode="lines+markers", 
            name=f"Media móvil ({window})",
            line=dict(color="#f093fb", width=4, shape='spline'),
            marker=dict(size=8, color="#f093fb", line=dict(width=2, color="white")),
            hovertemplate="<b>%{x}</b><br>Media: %{y:.1f}<extra></extra>"
        ))
        fig.update_layout(
            title=dict(text="📊 Volumen de Tweets en el Tiempo", font=dict(size=24, color="#667eea")),
            xaxis_title="Fecha",
            yaxis_title="Número de Tweets",
            template=template,
            hovermode="x unified",
            height=chart_height,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True, key="timeline_chart")
    else:
        st.info("ℹ️ No hay datos de fecha disponibles para análisis temporal")

if "🎤 Top Menciones" in selected_sections:
    st.markdown("---")
    st.markdown("### 🎤 Top Menciones")
    st.caption("Usuarios más mencionados en los tweets, indicando influencia y relevancia en la conversación")
    all_mentions = pd.Series([m for lst in dff["mentions"] if isinstance(lst, list) for m in lst]) if len(dff) else pd.Series(dtype=str)
    top_mentions = all_mentions.value_counts().head(15).reset_index()
    top_mentions.columns = ["handle","conteo"]

    if not top_mentions.empty:
        fig = px.bar(
            top_mentions.sort_values("conteo"), 
            x="conteo", 
            y="handle", 
            orientation="h",
            color="conteo",
            color_continuous_scale=["#667eea", "#764ba2", "#f093fb"],
            title="👥 Usuarios Más Mencionados"
        )
        fig.update_layout(
            template=template,
            coloraxis_showscale=False,
            height=chart_height,
            title=dict(font=dict(size=24, color="#667eea")),
            xaxis_title="Número de Menciones",
            yaxis_title="Usuario",
            hoverlabel=dict(bgcolor="white", font_size=14)
        )
        fig.update_traces(hovertemplate="<b>@%{y}</b><br>Menciones: %{x}<extra></extra>")
        st.plotly_chart(fig, use_container_width=True, key="top_mentions_chart")
    else:
        st.info("ℹ️ No hay menciones para mostrar")

if "🏷️ Hashtags Populares" in selected_sections:
    st.markdown("---")
    st.markdown("### 🏷️ Hashtags Populares")
    st.caption("Temas y etiquetas más utilizadas, revelando los tópicos de mayor interés")
    all_hash = pd.Series([h for lst in dff["hashtags"] if isinstance(lst, list) for h in lst]).astype(str).str.lower() if len(dff) else pd.Series(dtype=str)
    top_hash = all_hash.value_counts().head(10).reset_index()
    top_hash.columns = ["hashtag","conteo"]

    if not top_hash.empty:
        fig = px.bar(
            top_hash.sort_values("conteo"), 
            x="conteo", 
            y="hashtag", 
            orientation="h",
            color="conteo",
            color_continuous_scale=["#4facfe", "#00f2fe"],
            title="🔥 Top 10 Hashtags"
        )
        fig.update_layout(
            template=template,
            coloraxis_showscale=False,
            height=chart_height,
            title=dict(font=dict(size=24, color="#667eea")),
            xaxis_title="Frecuencia",
            yaxis_title="Hashtag"
        )
        fig.update_traces(hovertemplate="<b>#%{y}</b><br>Usos: %{x}<extra></extra>")
        st.plotly_chart(fig, use_container_width=True, key="top_hashtags_chart")
    else:
        st.info("ℹ️ No hay hashtags para mostrar")

if "🕸️ Red de Menciones" in selected_sections:
    st.markdown("---")
    st.markdown("### 🕸️ Red de Menciones y Comunidades")
    st.caption("Visualización de la red social: nodos representan usuarios, aristas son menciones, colores indican comunidades detectadas")
    edges = build_mention_edges(dff)

    if len(edges):
        G = nx.from_pandas_edgelist(edges, "src","dst", edge_attr="weight", create_using=nx.DiGraph())
        und = G.to_undirected()
        deg = dict(G.degree())
        indeg = dict(G.in_degree())
        outdeg = dict(G.out_degree())

        try:
            comms = list(nx.algorithms.community.greedy_modularity_communities(und))
        except Exception:
            comms = []
        
        node2comm = {}
        for i, c in enumerate(comms):
            for n in c:
                node2comm[n] = i
        for n in G.nodes():
            node2comm.setdefault(n, -1)

        pos = nx.spring_layout(G, k=0.5, seed=42, iterations=50)
        
        edge_x, edge_y = [], []
        for e in und.edges():
            x0, y0 = pos[e[0]]
            x1, y1 = pos[e[1]]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y, 
            mode='lines', 
            line=dict(width=1, color='rgba(125, 125, 125, 0.3)'),
            hoverinfo='none'
        )

        node_x, node_y, node_text, node_size, node_color = [], [], [], [], []
        palette = ["#667eea", "#764ba2", "#f093fb", "#4facfe", "#00f2fe", "#43e97b", "#38f9d7", "#fa709a", "#fee140", "#30cfd0"]
        
        for n in G.nodes():
            x, y = pos[n]
            node_x.append(x)
            node_y.append(y)
            c = node2comm.get(n, -1)
            node_color.append(palette[c % len(palette)] if c!=-1 else "#888888")
            d = deg.get(n, 0)
            node_size.append(10 + d*4)
            txt = f"<b>{n}</b><br>Grado: {d}<br>In: {indeg.get(n,0)} | Out: {outdeg.get(n,0)}<br>Comunidad: {c}"
            node_text.append(txt)

        keep_nodes = [n for n in G.nodes() if deg.get(n,0) >= min_mentions]
        
        node_trace = go.Scatter(
            x=node_x, y=node_y, 
            mode='markers+text',
            text=[n if n in keep_nodes else "" for n in G.nodes()],
            hovertext=node_text,
            hoverinfo="text",
            marker=dict(
                color=node_color,
                size=node_size,
                line=dict(width=2, color="white"),
                opacity=0.9
            ),
            textposition="top center",
            textfont=dict(size=10, color="white" if theme=="dark" else "black")
        )

        fig = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                title=dict(text='🌐 Grafo de Menciones (coloreado por comunidad)', font=dict(size=24, color="#667eea")),
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20,l=5,r=5,t=60),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                template=template,
                height=700,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
        )
        
        colA, colB = st.columns([2,1])
        with colA:
            st.plotly_chart(fig, use_container_width=True, key="network_graph")
        
        with colB:
            st.markdown("#### 📊 Centralidad")
            cent = pd.DataFrame({
                "user": list(deg.keys()),
                "degree": list(deg.values()),
                "in_degree": [indeg.get(u,0) for u in deg.keys()],
                "out_degree": [outdeg.get(u,0) for u in deg.keys()],
                "community": [node2comm.get(u,-1) for u in deg.keys()]
            })
            cent = cent[cent["degree"] >= min_mentions].sort_values("degree", ascending=False).head(20)
            
            fig2 = px.bar(
                cent.sort_values("degree"), 
                x="degree", 
                y="user", 
                orientation="h",
                color="degree",
                color_continuous_scale=["#667eea", "#f093fb"],
                title="Top Nodos por Grado"
            )
            fig2.update_layout(template=template, showlegend=False, height=500, coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True, key="centrality_chart")

            if len(comms):
                st.markdown("#### 🏘️ Comunidades")
                comm_sizes = pd.DataFrame({
                    "Comunidad": list(range(len(comms))), 
                    "Tamaño": [len(c) for c in comms]
                }).sort_values("Tamaño", ascending=False)
                
                fig3 = px.bar(
                    comm_sizes,
                    x="Tamaño",
                    y="Comunidad",
                    orientation="h",
                    color="Tamaño",
                    color_continuous_scale=["#43e97b", "#38f9d7"]
                )
                fig3.update_layout(template=template, height=300, showlegend=False, coloraxis_showscale=False)
                st.plotly_chart(fig3, use_container_width=True, key="community_chart")
    else:
        st.info("ℹ️ No hay suficientes menciones para construir el grafo")

if "😊 Análisis de Sentimiento" in selected_sections:
    st.markdown("---")
    st.markdown("### 😊 Análisis de Sentimiento")
    st.caption("Clasificación automática del tono emocional de los tweets: positivo, neutro o negativo")
    sent_counts = dff["sentiment_label"].value_counts(dropna=True).reindex(["Negativo","Neutro","Positivo"]).fillna(0)
    sdf = sent_counts.reset_index()
    sdf.columns = ["sentimiento","conteo"]

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = px.pie(
            sdf,
            values="conteo",
            names="sentimiento",
            hole=0.6,
            title="Distribución de Sentimiento",
            color_discrete_map={
                "Negativo": "#ff6b6b",
                "Neutro": "#ffd93d",
                "Positivo": "#6bcf7f"
            }
        )
        fig.update_traces(
            textposition='outside',
            textinfo='percent+label',
            marker=dict(line=dict(color='white', width=3))
        )
        fig.update_layout(
            template=template,
            height=500,
            title=dict(font=dict(size=24, color="#667eea")),
            font=dict(size=14)
        )
        st.plotly_chart(fig, use_container_width=True, key="sentiment_pie_chart")

    with col2:
        st.markdown("#### 📈 Estadísticas")
        for sent, count in zip(sdf["sentimiento"], sdf["conteo"]):
            pct = (count / sdf["conteo"].sum() * 100) if sdf["conteo"].sum() > 0 else 0
            color = {"Negativo": "#ff6b6b", "Neutro": "#ffd93d", "Positivo": "#6bcf7f"}[sent]
            st.markdown(f"**{sent}**: {int(count)} ({pct:.1f}%)")
            st.progress(pct/100)

if "📊 Datos Detallados" in selected_sections:
    st.markdown("---")
    st.markdown("### 📊 Datos Detallados")
    st.caption("Exploración profunda de usuarios, hashtags y términos más frecuentes en el dataset")

    tab1, tab2, tab3 = st.tabs(["👥 Usuarios", "🏷️ Hashtags", "☁️ Nube de Palabras"])

    with tab1:
        user_counts = dff["user"].value_counts().reset_index()
        user_counts.columns = ["Usuario", "Tweets"]
        user_counts["Porcentaje"] = (user_counts["Tweets"] / user_counts["Tweets"].sum() * 100).round(2)
        st.dataframe(user_counts, use_container_width=True, height=400)

    with tab2:
        all_hashes = [h for lst in dff["hashtags"] if isinstance(lst, list) for h in lst]
        hashtag_counts = pd.Series(all_hashes).value_counts().reset_index()
        hashtag_counts.columns = ["Hashtag", "Tweets"]
        hashtag_counts["Porcentaje"] = (hashtag_counts["Tweets"] / hashtag_counts["Tweets"].sum() * 100).round(2)
        st.dataframe(hashtag_counts, use_container_width=True, height=400)

    with tab3:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt
        if all_hashes:
            bg = "black" if theme=="dark" else "white"
            colormap = "plasma"
            wc = WordCloud(
                width=1200, 
                height=600, 
                background_color=bg, 
                colormap=colormap,
                relative_scaling=0.5,
                min_font_size=10
            ).generate(" ".join(all_hashes))
            fig_wc, ax_wc = plt.subplots(figsize=(12,6))
            ax_wc.imshow(wc, interpolation='bilinear')
            ax_wc.axis('off')
            st.pyplot(fig_wc)
        else:
            st.info("No hay hashtags para generar la nube de palabras")

if "🔗 Análisis Interactivo" in selected_sections:
    st.markdown("---")
    st.markdown("### 🔗 Análisis Interactivo: Longitud vs Hashtags")
    st.caption("Visualización enlazada: selecciona un área en el scatter plot para filtrar el histograma automáticamente")
    dff["_len"] = dff["text"].astype(str).str.len()
    dff["_n_hash"] = dff["hashtags"].apply(lambda x: len(x) if isinstance(x, list) else 0)

    brush = alt.selection_interval()
    scatter = alt.Chart(dff).mark_circle(size=80, opacity=0.7).encode(
        x=alt.X("_len:Q", title="Longitud del Tweet (caracteres)", scale=alt.Scale(zero=False)),
        y=alt.Y("_n_hash:Q", title="Número de Hashtags"),
        color=alt.condition(
            brush,
            alt.Color("sentiment_label:N", 
                      scale=alt.Scale(domain=["Negativo","Neutro","Positivo"], 
                                    range=["#ff6b6b","#ffd93d","#6bcf7f"]),
                      legend=alt.Legend(title="Sentimiento")),
            alt.value('lightgray')
        ),
        tooltip=["user:N", "_len:Q", "_n_hash:Q", "sentiment_label:N"]
    ).add_params(brush).properties(height=400, title="Selecciona un área para filtrar")

    hist = alt.Chart(dff).mark_bar(opacity=0.7).encode(
        x=alt.X("_len:Q", bin=alt.Bin(maxbins=40), title="Longitud del Tweet"),
        y=alt.Y("count():Q", title="Frecuencia"),
        color=alt.Color("sentiment_label:N", 
                        scale=alt.Scale(domain=["Negativo","Neutro","Positivo"], 
                                      range=["#ff6b6b","#ffd93d","#6bcf7f"]))
    ).transform_filter(brush).properties(height=250, title="Distribución de longitud (filtrada)")

    st.altair_chart((scatter & hist).resolve_scale(color='shared'), use_container_width=True)

if "🤖 Modelos Predictivos" in selected_sections:
    st.markdown("---")
    st.markdown("### 🤖 Modelos Predictivos y Clasificación")
    st.caption("Comparación de 3 modelos de machine learning: regresión lineal, clustering y clasificación de sentimiento")
    
    # Selector de modelos para comparar
    st.markdown("#### 🎯 Selecciona Modelos para Comparar")
    models_to_compare = st.multiselect(
        "Elige 2 o 3 modelos",
        options=["Regresión Lineal (Volumen)", "KMeans (Clustering)", "Logistic Regression (Sentimiento)"],
        default=["Regresión Lineal (Volumen)", "KMeans (Clustering)", "Logistic Regression (Sentimiento)"],
        help="Selecciona los modelos que deseas analizar y comparar"
    )
    
    model_results = {}
    
    # Modelo 1: Regresión Lineal para predicción de volumen
    if "Regresión Lineal (Volumen)" in models_to_compare:
        st.markdown("---")
        st.markdown("#### 📈 Modelo 1: Regresión Lineal - Predicción de Volumen")
        st.caption("Predice el volumen de tweets por hora usando regresión lineal simple")
        
        if dff["date"].notna().any():
            moddf = dff.copy()
            moddf["hour"] = pd.to_datetime(moddf["date"]).dt.hour
            y = moddf.groupby("hour").size().reindex(range(24)).fillna(0).values
            X = np.arange(24).reshape(-1,1)
            
            reg = LinearRegression().fit(X, y)
            y_pred = reg.predict(X)
            
            # Métricas
            mse = mean_squared_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            rmse = np.sqrt(mse)
            
            model_results["Regresión Lineal (Volumen)"] = {
                "MSE": mse,
                "RMSE": rmse,
                "R²": r2,
                "Tipo": "Regresión"
            }
            
            pred = pd.DataFrame({"hour": np.arange(24), "Real": y, "Predicción": y_pred})
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=pred["hour"],
                    y=pred["Real"],
                    name="Real",
                    marker_color="#667eea",
                    opacity=0.7
                ))
                fig.add_trace(go.Scatter(
                    x=pred["hour"],
                    y=pred["Predicción"],
                    name="Predicción Lineal",
                    mode="lines+markers",
                    line=dict(color="#f093fb", width=4),
                    marker=dict(size=10)
                ))
                fig.update_layout(
                    title=dict(text="Tweets por Hora: Real vs Predicción", font=dict(size=20, color="#667eea")),
                    xaxis_title="Hora del Día",
                    yaxis_title="Número de Tweets",
                    template=template,
                    height=400,
                    hovermode="x unified"
                )
                st.plotly_chart(fig, use_container_width=True, key="linear_regression_chart")
            
            with col2:
                st.markdown("##### 📊 Métricas del Modelo")
                st.metric("MSE", f"{mse:.2f}")
                st.metric("RMSE", f"{rmse:.2f}")
                st.metric("R² Score", f"{r2:.4f}")
                
                st.markdown("##### 📝 Interpretación")
                if r2 > 0.7:
                    st.success("✅ Buen ajuste del modelo")
                elif r2 > 0.4:
                    st.warning("⚠️ Ajuste moderado")
                else:
                    st.error("❌ Ajuste débil")
        else:
            st.info("ℹ️ No hay datos de fecha para predicción")
    
    # Modelo 2: KMeans para clustering de tópicos
    if "KMeans (Clustering)" in models_to_compare:
        st.markdown("---")
        st.markdown("#### 📚 Modelo 2: KMeans - Descubrimiento de Tópicos")
        st.caption("Agrupa tweets en clusters temáticos usando TF-IDF y KMeans")
        
        texts = dff["text"].astype(str)
        texts = texts[texts.str.strip() != ""].tolist()
        min_docs_for_topics = 10

        if len(texts) >= min_docs_for_topics:
            tfidf = TfidfVectorizer(min_df=1, max_df=0.95, ngram_range=(1,2), max_features=1000)
            try:
                X = tfidf.fit_transform(texts)
                vocab_size = len(tfidf.get_feature_names_out())
                
                if vocab_size > 0:
                    Kmax = max(2, min(k_topics, len(texts)-1, 20))
                    if Kmax >= 2:
                        km = KMeans(n_clusters=Kmax, n_init="auto", random_state=42)
                        labs = km.fit_predict(X)
                        
                        # Métricas
                        inertia = km.inertia_
                        from sklearn.metrics import silhouette_score
                        silhouette = silhouette_score(X, labs)
                        
                        model_results["KMeans (Clustering)"] = {
                            "Inercia": inertia,
                            "Silhouette": silhouette,
                            "Clusters": Kmax,
                            "Tipo": "Clustering"
                        }

                        centers = km.cluster_centers_
                        terms = np.array(tfidf.get_feature_names_out())
                        top_terms = []
                        for i in range(Kmax):
                            top_idx = centers[i].argsort()[-5:][::-1]
                            top_terms.append(", ".join(terms[top_idx]))

                        cluster_dist = pd.Series(labs).value_counts().sort_index().reset_index()
                        cluster_dist.columns = ["Cluster", "Tweets"]
                        cluster_dist["Top Terms"] = top_terms

                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            fig = px.bar(
                                cluster_dist,
                                x="Cluster",
                                y="Tweets",
                                color="Tweets",
                                color_continuous_scale=["#43e97b", "#38f9d7"],
                                title="Distribución de Tweets por Cluster",
                                hover_data=["Top Terms"]
                            )
                            fig.update_layout(
                                template=template,
                                height=400,
                                title=dict(font=dict(size=20, color="#667eea")),
                                coloraxis_showscale=False
                            )
                            st.plotly_chart(fig, use_container_width=True, key="kmeans_distribution_chart")
                        
                        with col2:
                            st.markdown("##### 📊 Métricas del Modelo")
                            st.metric("Inercia", f"{inertia:.2f}")
                            st.metric("Silhouette Score", f"{silhouette:.4f}")
                            st.metric("Número de Clusters", Kmax)
                            
                            st.markdown("##### 📝 Interpretación")
                            if silhouette > 0.5:
                                st.success("✅ Clusters bien definidos")
                            elif silhouette > 0.25:
                                st.warning("⚠️ Clusters moderados")
                            else:
                                st.error("❌ Clusters débiles")
                        
                        st.markdown("##### 🏷️ Términos Principales por Cluster")
                        st.dataframe(cluster_dist, use_container_width=True, height=300)
                    else:
                        st.warning("⚠️ No hay suficientes documentos únicos para clustering")
                else:
                    st.warning("⚠️ Vocabulario vacío después de TF-IDF")
            except Exception as e:
                st.error(f"❌ Error en clustering: {str(e)}")
        else:
            st.info(f"ℹ️ Se necesitan al menos {min_docs_for_topics} tweets para clustering")
    
    # Modelo 3: Logistic Regression para clasificación de sentimiento
    if "Logistic Regression (Sentimiento)" in models_to_compare:
        st.markdown("---")
        st.markdown("#### 😊 Modelo 3: Logistic Regression - Clasificación de Sentimiento")
        st.caption("Clasifica tweets en positivo, neutro o negativo usando regresión logística multinomial")
        
        # Preparar datos
        sent_df = dff[dff["sentiment_label"].notna()].copy()
        
        if len(sent_df) >= 20:
            texts_sent = sent_df["text"].astype(str).tolist()
            labels = sent_df["sentiment_label"].tolist()
            
            # Mapear labels a números
            label_map = {"Negativo": 0, "Neutro": 1, "Positivo": 2}
            y_sent = [label_map[l] for l in labels]
            
            # TF-IDF
            tfidf_sent = TfidfVectorizer(max_features=500, min_df=1, max_df=0.95)
            X_sent = tfidf_sent.fit_transform(texts_sent)
            
            # Split
            X_train, X_test, y_train, y_test = train_test_split(
                X_sent, y_sent, test_size=0.3, random_state=42, stratify=y_sent
            )
            
            # Entrenar modelo
            lr = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial')
            lr.fit(X_train, y_train)
            y_pred = lr.predict(X_test)
            y_pred_proba = lr.predict_proba(X_test)
            
            # Métricas
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            model_results["Logistic Regression (Sentimiento)"] = {
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "Tipo": "Clasificación"
            }
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("##### 📊 Matriz de Confusión")
                cm = confusion_matrix(y_test, y_pred)
                
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=["Negativo", "Neutro", "Positivo"],
                    y=["Negativo", "Neutro", "Positivo"],
                    colorscale=[[0, '#667eea'], [0.5, '#f093fb'], [1, '#43e97b']],
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 16},
                    hovertemplate="Real: %{y}<br>Predicho: %{x}<br>Cantidad: %{z}<extra></extra>"
                ))
                fig_cm.update_layout(
                    title=dict(text="Matriz de Confusión", font=dict(size=18, color="#667eea")),
                    xaxis_title="Predicción",
                    yaxis_title="Real",
                    template=template,
                    height=400
                )
                st.plotly_chart(fig_cm, use_container_width=True, key="confusion_matrix_chart")
            
            with col2:
                st.markdown("##### 📈 Métricas del Modelo")
                st.metric("Accuracy", f"{acc:.4f}")
                st.metric("Precision", f"{prec:.4f}")
                st.metric("Recall", f"{rec:.4f}")
                st.metric("F1-Score", f"{f1:.4f}")
                
                st.markdown("##### 📝 Interpretación")
                if acc > 0.8:
                    st.success("✅ Excelente clasificación")
                elif acc > 0.6:
                    st.warning("⚠️ Clasificación moderada")
                else:
                    st.error("❌ Clasificación débil")
            
            # Curvas ROC
            st.markdown("##### 📉 Curvas ROC por Clase")
            st.caption("Receiver Operating Characteristic: mide la capacidad del modelo para distinguir entre clases")
            
            from sklearn.preprocessing import label_binarize
            y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
            
            fig_roc = go.Figure()
            colors_roc = ["#ff6b6b", "#ffd93d", "#6bcf7f"]
            class_names = ["Negativo", "Neutro", "Positivo"]
            
            for i in range(3):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
                roc_auc = auc(fpr, tpr)
                fig_roc.add_trace(go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode='lines',
                    name=f'{class_names[i]} (AUC = {roc_auc:.3f})',
                    line=dict(color=colors_roc[i], width=3),
                    hovertemplate=f"<b>{class_names[i]}</b><br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>"
                ))
            
            fig_roc.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Aleatorio',
                line=dict(color='gray', width=2, dash='dash')
            ))
            
            fig_roc.update_layout(
                title=dict(text="Curvas ROC Multiclase", font=dict(size=18, color="#667eea")),
                xaxis_title="Tasa de Falsos Positivos (FPR)",
                yaxis_title="Tasa de Verdaderos Positivos (TPR)",
                template=template,
                height=500,
                hovermode="closest",
                legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="right", x=0.98)
            )
            st.plotly_chart(fig_roc, use_container_width=True, key="roc_curves_chart")
            
        else:
            st.info("ℹ️ Se necesitan al menos 20 tweets con sentimiento para clasificación")
    
    # Tabla comparativa de modelos
    if len(model_results) >= 2:
        st.markdown("---")
        st.markdown("### 📊 Tabla Comparativa de Modelos")
        st.caption("Comparación lado a lado de las métricas de desempeño de los modelos seleccionados")
        
        # Crear DataFrame comparativo
        comparison_data = []
        for model_name, metrics in model_results.items():
            row = {"Modelo": model_name, "Tipo": metrics["Tipo"]}
            for metric_name, metric_value in metrics.items():
                if metric_name != "Tipo":
                    row[metric_name] = f"{metric_value:.4f}" if isinstance(metric_value, float) else metric_value
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Mostrar tabla con estilo
        st.dataframe(
            comparison_df,
            use_container_width=True,
            height=200
        )
        
        # Visualización comparativa
        st.markdown("#### 📈 Comparación Visual de Métricas")
        
        # Preparar datos para visualización
        viz_data = []
        for model_name, metrics in model_results.items():
            for metric_name, metric_value in metrics.items():
                if metric_name != "Tipo" and isinstance(metric_value, float):
                    viz_data.append({
                        "Modelo": model_name,
                        "Métrica": metric_name,
                        "Valor": metric_value
                    })
        
        if viz_data:
            viz_df = pd.DataFrame(viz_data)
            
            fig_comp = px.bar(
                viz_df,
                x="Métrica",
                y="Valor",
                color="Modelo",
                barmode="group",
                color_discrete_sequence=["#667eea", "#f093fb", "#43e97b"],
                title="Comparación de Métricas entre Modelos"
            )
            fig_comp.update_layout(
                template=template,
                height=400,
                title=dict(font=dict(size=20, color="#667eea")),
                xaxis_title="Métrica",
                yaxis_title="Valor",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_comp, use_container_width=True, key="model_comparison_chart")
        
        # Recomendación
        st.markdown("#### 💡 Recomendación")
        if "Logistic Regression (Sentimiento)" in model_results:
            lr_acc = model_results["Logistic Regression (Sentimiento)"]["Accuracy"]
            if lr_acc > 0.8:
                st.success("✅ El modelo de Logistic Regression muestra excelente desempeño para clasificación de sentimiento")
            elif lr_acc > 0.6:
                st.info("ℹ️ El modelo de Logistic Regression tiene desempeño moderado. Considera ajustar hiperparámetros o aumentar datos de entrenamiento")
            else:
                st.warning("⚠️ El modelo de Logistic Regression necesita mejoras. Revisa la calidad de los datos y considera feature engineering")

