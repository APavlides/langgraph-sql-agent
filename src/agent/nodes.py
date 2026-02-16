"""Agent node functions for Structured Data Agent."""

import glob
import os
from typing import Any, Callable

import pandas as pd
from langchain.chat_models.base import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.state import AgentState


def list_tables(state: AgentState) -> dict[str, Any]:
    """Scans the data/ directory for CSV files."""
    csv_files = glob.glob("data/*.csv")
    table_names = [os.path.splitext(os.path.basename(f))[0] for f in csv_files]
    return {"table_names": table_names}

def get_schema(state: AgentState) -> dict[str, Any]:
    """Reads the head of each CSV to determine columns and types."""
    table_names = state["table_names"]
    schema_info = []
    
    for name in table_names:
        try:
            df = pd.read_csv(f"data/{name}.csv", nrows=1)
            columns = ", ".join([f"{col} ({str(dtype)})" for col, dtype in df.dtypes.items()])
            schema_info.append(f"Table: {name}\nColumns: {columns}")
        except Exception as e:
            schema_info.append(f"Table: {name}\nError reading schema: {e}")
            
    return {"schema_info": "\n\n".join(schema_info)}

def create_generate_code_node(llm: BaseChatModel) -> Callable[[AgentState], dict[str, Any]]:
    """Generates Pandas code to answer the user query."""
    
    def generate_code(state: AgentState) -> dict[str, Any]:
        messages = state["messages"]
        question = messages[-1].content
        schema = state["schema_info"]
        table_names = state["table_names"]
        
        system_prompt = """You are a highly capable data analyst using Pandas.
Your task is to write a Python function `analyze_data(dfs)` that takes a dictionary of dataframes `dfs` and returns the answer to the user's question.
The keys in `dfs` correspond to the table names provided in the schema.

Requirements:
1.  The function MUST be named `analyze_data`.
2.  It MUST accept a single argument `dfs` (a dictionary of DataFrames).
3.  It MUST return the result (str, int, float, or dataframe info).
4.  Do NOT include any import statements. Assume `import pandas as pd` is available.
5.  Do NOT load data from files. Use the `dfs` dictionary.
6.  Return ONLY the python code. No markdown formatting, no backticks.
"""

        user_prompt = f"""Schema:
{schema}

User Question:
{question}
"""
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = llm.invoke(messages)
        code = response.content.replace("```python", "").replace("```", "").strip()
        
        return {"python_code": code}

    return generate_code

def execute_code(state: AgentState) -> dict[str, Any]:
    """Executes the generated pandas code."""
    table_names = state["table_names"]
    code = state["python_code"]
    
    dfs = {}
    for name in table_names:
        dfs[name] = pd.read_csv(f"data/{name}.csv")
        
    # Prepare execution environment
    local_scope = {"dfs": dfs, "pd": pd}
    
    try:
        # Execute the function definition
        exec(code, {}, local_scope)
        
        # Check if function exists
        if "analyze_data" not in local_scope:
            return {"execution_result": "Error: The code did not define an 'analyze_data' function."}
            
        # Call the function
        result = local_scope["analyze_data"](dfs)
        return {"execution_result": str(result)}
        
    except Exception as e:
        return {"execution_result": f"Error executing code: {e}"}
