# tools/agent_tools.py
from langchain_core.tools import tool
import pandas as pd
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama

# --- CONFIG GLOBALE (à adapter) ---
CHROMA_DIR = "chroma_db_prodopti"
EMBEDDING_MODEL = "qwen3-embedding:8b"  # ou 4b
LLM_MODEL = "qwen3:8b"

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

llm = ChatOllama(model=LLM_MODEL, temperature=0.15)

@tool
def search_knowledge_base(query: str) -> str:
    """Recherche dans la base de connaissances (PDFs lean, TPM, Kaizen, OEE, etc.)"""
    docs = retriever.invoke(query)
    if not docs:
        return "Aucune information pertinente trouvée dans les documents."
    
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'inconnu')}] {doc.page_content[:800]}..."
        for doc in docs
    )
    return f"CONTEXTE PERTINENT :\n{context}"

@tool
def analyze_production_csv(csv_path: str) -> str:
    """Analyse un fichier CSV de production et retourne un rapport avec OEE et métriques clés.
    Utilise uniquement des chemins valides dans le dossier data/."""
    import os
    if not os.path.exists(csv_path):
        return f"Fichier non trouvé : {csv_path}"
    
    try:
        df = pd.read_csv(csv_path)
        if 'planned_minutes' not in df.columns or 'downtime_minutes' not in df.columns:
            return "Colonnes attendues manquantes (exemple : planned_minutes, downtime_minutes, pieces_produced, pieces_ok)"
        
        total_planned = df['planned_minutes'].sum()
        total_down = df['downtime_minutes'].sum()
        avail = (total_planned - total_down) / total_planned if total_planned > 0 else 0
        
        # OEE simplifié (suppose performance et qualité approximatives)
        report = f"""
Résumé CSV :
- Lignes : {len(df)}
- Temps planifié total : {total_planned} min
- Arrêts imprévus : {total_down} min
- Disponibilité globale : {avail:.1%}

Détail par machine/shift :
{df[['timestamp','machine_id','shift','downtime_minutes']].to_string(index=False)}
"""
        return report
    except Exception as e:
        return f"Erreur analyse CSV : {str(e)}"

@tool
def calculate_oee(available_min: float, runtime_min: float, ideal_cycle_sec: float, pieces_ok: int) -> str:
    """Calcule l'OEE classique : Disponibilité × Performance × Qualité
    - available_min : temps disponible planifié
    - runtime_min : temps machine réellement en marche
    - ideal_cycle_sec : temps cycle théorique par pièce (secondes)
    - pieces_ok : pièces bonnes produites"""
    if available_min <= 0:
        return "Temps disponible invalide"
    
    availability = runtime_min / available_min
    performance = (pieces_ok * ideal_cycle_sec / 60) / runtime_min if runtime_min > 0 else 0
    quality = 1.0  # à affiner plus tard si rebuts connus
    
    oee = availability * performance * quality * 100
    return f"OEE = {oee:.1f}%  (Disponibilité {availability:.1%} × Performance {performance:.1%} × Qualité 100%)"