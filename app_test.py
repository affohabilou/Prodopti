# app.py - ProdOpti : Interface Streamlit très conviviale (version finale)
# Lance avec : streamlit run app.py

import streamlit as st
import pandas as pd
import sqlite3
import os
from datetime import datetime
import tempfile

# Imports corrects et stables (LangChain 0.3.x / 1.0+ + Ollama 2026)
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# ────────────────────────────────────────────────
# CONFIGURATION GLOBALE
# ────────────────────────────────────────────────
DB_FILE = 'prodopti_history.db'
MODEL_LLM = "qwen3:8b"  # Léger et rapide (change en 8b si plus de RAM)
MODEL_EMBED = "qwen3-embedding:8b"  # Léger pour embeddings
CHROMA_DIR = "chroma_db_prodopti"
DATA_DIR = "data"

# ────────────────────────────────────────────────
# Historique SQLite (toutes interactions sauvegardées)
# ────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            question TEXT,
            reponse TEXT
        )
    ''')
    conn.commit()
    conn.close()

def log_interaction(question, reponse):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO interactions (timestamp, question, reponse) VALUES (?, ?, ?)", 
              (timestamp, question, reponse))
    conn.commit()
    conn.close()

def get_historique():
    if not os.path.exists(DB_FILE):
        return []
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT timestamp, question, reponse FROM interactions ORDER BY id DESC LIMIT 50")
    rows = c.fetchall()
    conn.close()
    return rows

init_db()

# ────────────────────────────────────────────────
# Chargement RAG (Chroma) + LLM (chain simple et forcée sur PDFs)
# ────────────────────────────────────────────────
@st.cache_resource
def load_rag_chain():
    embeddings = OllamaEmbeddings(model=MODEL_EMBED)
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="prodopti_knowledge"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    llm = ChatOllama(model=MODEL_LLM, temperature=0.1, num_ctx=8192)

    prompt = PromptTemplate.from_template("""
Tu es ProdOpti, expert en optimisation de production industrielle.
Réponds UNIQUEMENT avec les informations présentes dans les extraits ci-dessous.
Si l'information n'est pas dans les extraits, réponds EXACTEMENT :
"Je n'ai pas cette information dans mes documents actuels."

Extraits pertinents des PDFs :
{context}

Question : {question}

Réponse en français, structurée et professionnelle :
- Résumé clair de la demande
- Réponse basée uniquement sur les extraits
- Principes clés ou exemples tirés des documents
- Suggestions concrètes si présentes dans les documents
""")

    chain = (
        {"context": retriever | (lambda docs: "\n\n".join(doc.page_content for doc in docs)),
         "question": lambda x: x}
        | prompt
        | llm
    )
    return chain

rag_chain = load_rag_chain()

# ────────────────────────────────────────────────
# INTERFACE TRÈS CONVIVIALE
# ────────────────────────────────────────────────
st.set_page_config(page_title="ProdOpti", page_icon="⚙️", layout="wide")

# CSS pour rendre l'app belle et moderne
st.markdown("""
<style>
    .main-header {font-size: 3.2rem; color: #1E88E5; text-align: center; margin-bottom: 0.5rem;}
    .sub-header {font-size: 1.3rem; color: #455A64; text-align: center; margin-bottom: 2rem;}
    .chat-message {padding: 1.2rem; border-radius: 1rem; margin-bottom: 1.2rem; box-shadow: 0 2px 10px rgba(0,0,0,0.1);}
    .user-message {background-color: #E3F2FD; margin-left: 15%;}
    .assistant-message {background-color: #FFF3E0; margin-right: 15%;}
    .stButton>button {background-color: #1E88E5; color: white; border-radius: 0.8rem; font-weight: bold;}
    .stTextArea>div>div>textarea {border-radius: 0.8rem; border: 1px solid #1E88E5;}
</style>
""", unsafe_allow_html=True)

# Header principal
st.markdown('<h1 class="main-header">⚙️ ProdOpti</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Ton assistant IA local pour l’optimisation des processus de production</p>', unsafe_allow_html=True)

# Sidebar élégante
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/factory.png", width=100)
    st.title("ProdOpti")
    st.markdown(f"**Modèle actif** : {MODEL_LLM}")
    st.markdown("**Base de connaissances** : tes PDFs (Kaizen, 5S, TPM, OEE...)")
    st.divider()
    st.markdown("**Navigation**")
    page = st.radio("", ["🤖 Assistant", "📈 Dashboard", "📜 Historique"])
    st.divider()
    st.caption("100% local · Ollama · Aucun envoi de données")

# Onglets / Pages
tab1, tab2, tab3 = st.tabs(["Assistant Interactif", "Tableau de bord", "Historique"])

# ────────────────────────────────────────────────
# Tab 1 : Assistant Interactif (chat moderne)
# ────────────────────────────────────────────────
with tab1:
    st.header("Parle à ProdOpti")
    st.markdown("Pose ta question sur le Lean, Kaizen, TPM, OEE... Les réponses viennent de tes documents.")

    # Historique de chat dans la session
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Affichage des messages
    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(f"<div class='chat-message user-message'>{message['content']}</div>", unsafe_allow_html=True)
        else:
            with st.chat_message("assistant"):
                st.markdown(f"<div class='chat-message assistant-message'>{message['content']}</div>", unsafe_allow_html=True)

    # Input
    col_input, col_upload = st.columns([5, 2])
    with col_input:
        question = st.text_input("Ta question :", key="input_question", label_visibility="collapsed")
    with col_upload:
        uploaded_file = st.file_uploader("Ajoute CSV/PDF", type=["csv", "pdf"], label_visibility="collapsed")

    if st.button("Envoyer 🚀", type="primary") and question.strip():
        # Ajout message utilisateur
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(f"<div class='chat-message user-message'>{question}</div>", unsafe_allow_html=True)

        file_path = None
        if uploaded_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                tmp.write(uploaded_file.getvalue())
                file_path = tmp.name
            question += f" (fichier joint : {file_path})"

        # Réponse
        with st.chat_message("assistant"):
            with st.spinner("ProdOpti consulte tes documents..."):
                try:
                    result = rag_chain.invoke(question)
                    output = result.content
                    st.markdown(f"<div class='chat-message assistant-message'>{output}</div>", unsafe_allow_html=True)
                    log_interaction(question, output)
                except Exception as e:
                    error = f"Erreur : {str(e)}\nVérifie Ollama (`ollama serve`)."
                    st.markdown(f"<div class='chat-message assistant-message'>{error}</div>", unsafe_allow_html=True)

        st.session_state.messages.append({"role": "assistant", "content": output if 'output' in locals() else error})

        if file_path and os.path.exists(file_path):
            os.unlink(file_path)

# ────────────────────────────────────────────────
# Tab 2 : Dashboard
# ────────────────────────────────────────────────
with tab2:
    st.header("Tableau de bord production")
    uploaded_csv = st.file_uploader("Charge un CSV production", type="csv")

    if uploaded_csv:
        df = pd.read_csv(uploaded_csv)
        st.subheader("Aperçu des données")
        st.dataframe(df.head(10), use_container_width=True)

        st.subheader("Métriques clés")
        cols = st.columns(4)
        if 'temps_arret' in df.columns:
            cols[0].metric("Arrêt moyen", f"{df['temps_arret'].mean():.1f} min")
        if 'rendement' in df.columns:
            cols[1].metric("Rendement moyen", f"{df['rendement'].mean():.1f}%")
        if 'oee' in df.columns:
            cols[2].metric("OEE moyen", f"{df['oee'].mean():.1f}%")
        cols[3].metric("Lignes analysées", len(df))

# ────────────────────────────────────────────────
# Tab 3 : Historique
# ────────────────────────────────────────────────
with tab3:
    st.header("Historique des interactions")
    hist = get_historique()
    if hist:
        for ts, q, r in hist:
            with st.expander(f"{ts} – {q[:80]}{'...' if len(q) > 80 else ''}"):
                st.markdown("**Question :** " + q)
                st.markdown("**Réponse :** " + r)
    else:
        st.info("Aucune interaction pour l'instant.")

    if st.button("Effacer l'historique"):
        if os.path.exists(DB_FILE):
            os.remove(DB_FILE)
        st.success("Historique effacé ! Recharge la page.")
        st.rerun()

# Footer
st.markdown("---")
st.caption("ProdOpti © 2026 – 100% local – Ollama + tes documents")