"""Tests for agent state management."""

from langchain_core.messages import HumanMessage

from src.agent.state import AgentState


def test_agent_state_keys():
    """Test agent state has the correct keys."""
    state = AgentState(
        messages=[HumanMessage(content="Analyze sales")],
        table_names=["sales", "users"],
        schema_info="Table: sales...",
        python_code="print('hello')",
        execution_result="hello",
    )
    
    assert "messages" in state
    assert "table_names" in state
    assert "schema_info" in state
    assert "python_code" in state
    assert "execution_result" in state
    assert len(state["table_names"]) == 2
