# app.py - ProdOpti : Intelligence Industrielle Intégrée
import streamlit as st
import pandas as pd
import sqlite3
import os
from datetime import datetime
import tempfile

# Imports stables LangChain
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma

# Import direct du moteur de calcul (pour éviter les erreurs d'objets Tools)
from tools.csv_analyzer import analyze_production_csv

# ────────────────────────────────────────────────
# CONFIGURATION GLOBALE
# ────────────────────────────────────────────────
DB_FILE = 'prodopti_history.db'
MODEL_LLM = "qwen3:8b"
MODEL_EMBED = "qwen3-embedding:8b"
CHROMA_DIR = "chroma_db_prodopti"
DATA_DIR = "data"

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# ────────────────────────────────────────────────
# HISTORIQUE SQLITE
# ────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS interactions 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, question TEXT, reponse TEXT)''')
    conn.commit()
    conn.close()

def log_interaction(question, reponse):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO interactions (timestamp, question, reponse) VALUES (?, ?, ?)", (timestamp, question, reponse))
    conn.commit()
    conn.close()

def get_historique():
    if not os.path.exists(DB_FILE): return []
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT timestamp, question, reponse FROM interactions ORDER BY id DESC LIMIT 50")
    rows = c.fetchall()
    conn.close()
    return rows

init_db()

# ────────────────────────────────────────────────
# CHARGEMENT RAG (Cerveau PDF)
# ────────────────────────────────────────────────
@st.cache_resource
def load_rag_chain():
    embeddings = OllamaEmbeddings(model=MODEL_EMBED)
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="prodopti_knowledge"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    llm = ChatOllama(model=MODEL_LLM, temperature=0.1)

    prompt = PromptTemplate.from_template("""
    Tu es ProdOpti, expert 
    en optimisation industrielle. 
    Réponds en utilisant les documents suivants. Si tu ne sais pas, dis-le.
    
    Context: {context}
    Question: {question}
    """)

    chain = (
        {"context": retriever | (lambda docs: "\n\n".join(doc.page_content for doc in docs)), "question": lambda x: x}
        | prompt | llm
    )
    return chain

rag_chain = load_rag_chain()

# ────────────────────────────────────────────────
# INTERFACE STREAMLIT (UI)
# ────────────────────────────────────────────────
st.set_page_config(page_title="ProdOpti Expert", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
    .main-header {font-size: 3rem; color: #1E88E5; text-align: center;}
    .chat-message {padding: 1rem; border-radius: 0.8rem; margin-bottom: 1rem; box-shadow: 0 2px 5px rgba(0,0,0,0.05);}
    .user-message {background-color: #E3F2FD; border-left: 5px solid #1E88E5;}
    .assistant-message {background-color: #F5F5F5; border-left: 5px solid #4CAF50;}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">⚙️ ProdOpti Expert</h1>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/factory.png", width=80)
    st.title("ProdOpti v2")
    page = st.radio("Navigation", ["🤖 Assistant IA", "📈 Dashboard OEE", "📜 Historique"])
    st.divider()
    st.caption(f"Modèle: {MODEL_LLM} (Local)")

# ────────────────────────────────────────────────
# PAGE 1 : ASSISTANT IA
# ────────────────────────────────────────────────
if page == "🤖 Assistant IA":
    st.header("Analyseur Théorique & Pratique")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(f"<div class='chat-message {msg['role']}-message'>{msg['content']}</div>", unsafe_allow_html=True)

    if query := st.chat_input("Posez votre question sur le Lean ou vos fichiers..."):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("ProdOpti réfléchit..."):
                # Logique simplifiée : si mention de calcul/csv, on suggère le Dashboard
                if any(x in query.lower() for x in ["csv", "calcul", "oee", "trs"]):
                    response_text = "Pour une analyse précise de vos chiffres de production, veuillez charger votre fichier dans l'onglet **Dashboard OEE**."
                else:
                    res = rag_chain.invoke(query)
                    response_text = res.content
                
                st.markdown(response_text)
                log_interaction(query, response_text)
                st.session_state.messages.append({"role": "assistant", "content": response_text})

# ────────────────────────────────────────────────
# PAGE 2 : DASHBOARD OEE (Moteur de calcul réel)
# ────────────────────────────────────────────────
elif page == "📈 Dashboard OEE":
    st.header("Tableau de Bord de Performance")
    uploaded_csv = st.file_uploader("Charger un fichier de production (CSV)", type="csv")

    if uploaded_csv:
        # 1. Aperçu
        df_raw = pd.read_csv(uploaded_csv)
        st.subheader("Données brutes")
        st.dataframe(df_raw.head(5), use_container_width=True)

        # 2. Calculs via le moteur Python
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(uploaded_file_bytes := uploaded_csv.getvalue())
            temp_path = tmp.name

        if st.button("Lancer l'analyse experte"):
            with st.spinner("Calcul en cours..."):
                rapport = analyze_production_csv(temp_path)
                st.success("Analyse terminée !")
                st.text_area("Rapport ProdOpti", rapport, height=400)

# ────────────────────────────────────────────────
# PAGE 3 : HISTORIQUE
# ────────────────────────────────────────────────
else:
    st.header("Dernières interventions")
    for ts, q, r in get_historique():
        with st.expander(f"{ts} - {q[:50]}..."):
            st.write(f"**Question:** {q}")
            st.write(f"**Réponse:** {r}")

st.markdown("---")
st.caption("ProdOpti 2026 - Optimisation par Intelligence Locale")