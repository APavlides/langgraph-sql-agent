"""CLI entry point for the Structured Data Agent."""

import argparse
import sys
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from src.agent.graph import create_agent
from src.config import Settings

console = Console()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Structured Data Agent")
    parser.add_argument("question", help="Question to ask about the data")
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    # Dummy settings - modify src/config.py if needed to remove old validation
    settings = Settings() 
    
    # Initialize checkpointer for human-in-the-loop state persistence
    memory = MemorySaver()
    agent = create_agent(settings, checkpointer=memory)
    
    # Generate unique thread ID
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    console.print(Panel(f"Question: {args.question}", title="Starting Agent", border_style="blue"))
    
    # Initial run - will stop before execute_code
    # Use stream to show progress if needed, or invoke. 
    # With invoke, it returns final state (or state at interruption).
    
    print("--- Planning and Coding ---")
    current_state = agent.invoke(
        {"messages": [HumanMessage(content=args.question)]},
        config
    )
    
    # Check if we are interrupted
    snapshot = agent.get_state(config)
    if snapshot.next:
        # We are paused. The next node is execute_code.
        # The current state should have the generated code.
        code = snapshot.values.get("python_code", "")
        
        console.print(Panel(Markdown(f"```python\n{code}\n```"), title="Generated Code", border_style="yellow"))
        
        user_input = input("Execute this code? (y/n): ").strip().lower()
        
        if user_input == 'y':
            print("--- Executing ---")
            # Resume execution
            # Passing None as input to proceed with existing state
            result = agent.invoke(None, config)
            
            final_answer = result.get("execution_result", "No result")
            console.print(Panel(final_answer, title="Final Answer", border_style="green"))
        else:
            print("Execution cancelled.")
    else:
        print("Agent finished without interruption (unexpected).")
        print(current_state)

    return 0

if __name__ == "__main__":
    sys.exit(main())
