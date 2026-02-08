# test_rag.py  (version interactive CLI)
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# CONFIG
EMBEDDING_MODEL = "qwen3-embedding:8b"   # ou "qwen3-embedding:4b" si plus léger
LLM_MODEL = "qwen3:8b"
CHROMA_DIR = "chroma_db_prodopti"

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url="http://localhost:11434"
)

vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings,
    collection_name="prodopti_knowledge"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 6})  # ou 8 si tu veux plus de contexte

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0.2,
    num_ctx=6144
)

prompt_template = """
Tu es ProdOpti, expert en optimisation industrielle.
Utilise UNIQUEMENT les extraits suivants pour répondre.
Si l'information n'est pas dans les extraits, dis "Je n'ai pas cette information dans mes documents actuels."

CONTEXTE :
{context}

Question : {question}

Réponse structurée en français :
- Définition claire
- Principes clés (si applicable)
- Exemple concret ou bénéfices
"""

prompt = ChatPromptTemplate.from_template(prompt_template)

chain = (
    {
        "context": retriever | (lambda docs: "\n\n".join(
            f"[Source: {doc.metadata.get('source', 'inconnu')}] {doc.page_content}"
            for doc in docs
        )),
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# === MODE INTERACTIF EN LIGNE DE COMMANDE ===
if __name__ == "__main__":
    print("\n" + "="*60)
    print("ProdOpti RAG - Pose tes questions (tape 'exit' ou 'quit' pour arrêter)")
    print("Exemples :")
    print("  - Qu'est-ce que les 5S ?")
    print("  - Explique les piliers du TPM")
    print("  - Quels sont les 25 outils Lean ?")
    print("="*60 + "\n")

    while True:
        question = input("\nTa question : ").strip()
        
        if question.lower() in ['exit', 'quit', 'q', 'arrêter']:
            print("Au revoir !")
            break
            
        if not question:
            print("Pose une vraie question svp :)")
            continue
            
        print("\nRéflexion en cours...\n")
        
        try:
            response = chain.invoke(question)
            print("Réponse :\n")
            print(response)
            print("\n" + "-"*80)
        except Exception as e:
            print(f"Erreur : {e}")
            print("Vérifie que Ollama tourne et que les modèles sont chargés.")