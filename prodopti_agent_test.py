from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# Configuration du modèle (ajuste num_ctx si besoin)
llm = ChatOllama(
    model="qwen3:8b",
    temperature=0.15,
    num_ctx=6144,           # 4096 ou 6144 → bon compromis vitesse/qualité
)

# Prompt système que tu peux copier/coller de tes meilleurs résultats
system_prompt = """
Tu es ProdOpti, un expert en optimisation des processus de production industrielle.
Réponds TOUJOURS de façon très structurée en français :
1. Résumé clair des données fournies
2. Calculs et analyses clés (OEE, pertes, performance...)
3. Causes probables (numérotées)
4. Actions concrètes prioritaires (numérotées + impact estimé si possible)
Sois factuel, professionnel, utilise des unités et des chiffres précis.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{question}")
])

chain = prompt | llm

# Exemple d'utilisation
if __name__ == "__main__":
    question = input("Pose ta question sur la production : \n")
    response = chain.invoke({"question": question})
    print("\nRéponse de ProdOpti :\n")
    print(response.content)