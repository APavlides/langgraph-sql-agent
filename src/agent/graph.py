"""Agent graph construction for Structured Data Agent."""

from typing import Any

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (create_generate_code_node, execute_code,
                             get_schema, list_tables)
from src.agent.state import AgentState
from src.config import Settings


def create_llm(settings: Settings) -> ChatOllama:
    if settings.llm_model is None:
        raise ValueError("LLM_MODEL is not configured")
    if settings.ollama_base_url is None:
        raise ValueError("OLLAMA_BASE_URL is not configured")

    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
    )


def create_agent(settings: Settings, checkpointer: Any = None) -> Any:
    # Initialize LLM
    llm = create_llm(settings)

    # Initialize Graph
    graph = StateGraph(AgentState)

    # Add Nodes
    graph.add_node("list_tables", list_tables)
    graph.add_node("get_schema", get_schema)
    graph.add_node("generate_code", create_generate_code_node(llm))
    graph.add_node("execute_code", execute_code)

    # Add Edges
    graph.add_edge(START, "list_tables")
    graph.add_edge("list_tables", "get_schema")
    graph.add_edge("get_schema", "generate_code")
    graph.add_edge("generate_code", "execute_code")
    graph.add_edge("execute_code", END)

    # Compile with Human-in-the-Loop check
    return graph.compile(checkpointer=checkpointer, interrupt_before=["execute_code"])


def visualize_graph(settings: Settings) -> str:
    return str(create_agent(settings).get_graph().draw_mermaid())
