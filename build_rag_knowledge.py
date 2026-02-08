# build_rag_knowledge.py
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Chemins
DATA_DIR = "data"
CHROMA_DIR = "chroma_db_prodopti"  # dossier où sera stockée la base vectorielle

# 1. Charger tous les PDFs du dossier data/
documents = []
for filename in os.listdir(DATA_DIR):
    if filename.lower().endswith(".pdf"):
        filepath = os.path.join(DATA_DIR, filename)
        loader = PyPDFLoader(filepath)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = filename  # pour traçabilité
        documents.extend(docs)
        print(f"Chargé : {filename} ({len(docs)} pages)")

if not documents:
    print("Aucun PDF trouvé dans data/ !")
    exit()

# 2. Découper en chunks (taille raisonnable pour qwen3)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,          # ~200-300 tokens
    chunk_overlap=200,
    length_function=len,
)

chunks = text_splitter.split_documents(documents)
print(f"Nombre de chunks créés : {len(chunks)}")

# 3. Embeddings avec Ollama (qwen3:8b fait aussi office d'embedder)
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:8b",
    base_url="http://localhost:11434",
)

# 4. Créer / mettre à jour la base Chroma
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_DIR,
    collection_name="prodopti_knowledge"
)

print(f"Base de connaissances créée/mise à jour dans : {CHROMA_DIR}")
print("Prêt pour le RAG !")