"""State schema for the LangGraph SQL Agent."""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    State schema for the structured data agent.

    Attributes:
        messages: Conversation history.
        table_names: List of available CSV tables found in data/.
        schema_info: Textual representation of the schema (columns, types).
        python_code: The generated Pandas code to answer the query.
        execution_result: The output of the executed code (or error message).
    """

    messages: Annotated[list[BaseMessage], add_messages]
    table_names: list[str]
    schema_info: str
    python_code: str
    execution_result: str

