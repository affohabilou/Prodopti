from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import CharacterTextSplitter

def creer_base_connaissances(dossier_docs):
    """
    Crée une base vectorielle locale à partir de PDFs dans un dossier.
    """
    loader = DirectoryLoader(dossier_docs, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    embeddings = OllamaEmbeddings(model="llama3.2:3b")
    db = Chroma.from_documents(texts, embeddings, persist_directory="./chroma_db")
    db.persist()
    return db

def charger_base_connaissances():
    """
    Charge la base existante.
    """
    embeddings = OllamaEmbeddings(model="llama3.2:3b")
    return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

def query_base(db, question):
    """
    Recherche dans la base et retourne les extraits pertinents.
    """
    results = db.similarity_search(question, k=3)
    return "\n".join([doc.page_content for doc in results])