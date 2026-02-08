# agent_cli.py – Version LangGraph ReAct simple (2026 stable)

from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# Tes outils (exemples simples – remplace par les tiens)
@tool
def search_knowledge_base(query: str) -> str:
    """Recherche dans les documents"""
    return "Résultat RAG simulé pour: " + query

@tool
def analyze_production_csv(path: str) -> str:
    """Analyse CSV de production"""
    return f"Analyse du CSV {path}: OEE moyen 72%, arrêts 45 min"

tools = [search_knowledge_base, analyze_production_csv]

llm = ChatOllama(model="qwen3:8b", temperature=0.15)
llm_with_tools = llm.bind_tools(tools)

# État de l'agent
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# Fonction appel modèle
def call_model(state: AgentState, config: RunnableConfig):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# Fonction exécution outils
def tool_node(state: AgentState):
    outputs = []
    for tool_call in state["messages"][-1].tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_result = next(t for t in tools if t.name == tool_name).invoke(tool_args)
        outputs.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "name": tool_name,
            "content": str(tool_result)
        })
    return {"messages": outputs}

# Router : décide si outils ou fin
def should_continue(state: AgentState):
    last_msg = state["messages"][-1]
    if not last_msg.tool_calls:
        return END
    return "tools"

# Construction du graph
workflow = StateGraph(state_schema=AgentState)

workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
workflow.add_edge("tools", "agent")

app = workflow.compile()

# CLI interactive
if __name__ == "__main__":
    print("ProdOpti Agent – LangGraph ReAct simple")
    print("Tape 'exit' pour quitter\n")

    messages = []

    while True:
        q = input("Question : ").strip()
        if q.lower() in ['exit', 'quit', 'q']:
            break
        if not q:
            continue

        messages.append(HumanMessage(content=q))
        print("\nAgent réfléchit...\n")

        result = app.invoke({"messages": messages})
        final_msg = result["messages"][-1]

        print("Réponse finale :\n" + final_msg.content)
        print("\n" + "-"*80 + "\n")

        # Met à jour l'historique pour la prochaine boucle
        messages = result["messages"]