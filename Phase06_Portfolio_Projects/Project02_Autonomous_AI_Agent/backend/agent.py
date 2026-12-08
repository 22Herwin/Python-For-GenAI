"""LangGraph-style ReAct loop kept provider-neutral for easier testing."""

import json
from backend.tools import TOOLS

SYSTEM = "Use tools when useful. Return JSON tool calls as {tool, arguments}; otherwise return a final answer."

class AutonomousAgent:
    def __init__(self, llm, max_iterations: int = 15): self.llm, self.max_iterations = llm, max_iterations
    def run(self, query: str, session_id: str = "default", on_event=None) -> dict:
        messages, calls = [{"role": "user", "content": query}], []
        for iteration in range(1, self.max_iterations + 1):
            output = self.llm(SYSTEM, messages)
            if isinstance(output, str):
                try: command = json.loads(output)
                except json.JSONDecodeError: return {"answer": output, "tool_calls": calls, "iterations": iteration}
            else: command = output
            if "tool" not in command: return {"answer": command.get("answer", str(command)), "tool_calls": calls, "iterations": iteration}
            name, arguments = command["tool"], dict(command.get("arguments", {}))
            if name == "save_note": arguments["session_id"] = session_id
            if name not in TOOLS: result = f"Unknown tool: {name}"
            else: result = TOOLS[name](**arguments)
            calls.append({"tool": name, "input": arguments, "result": result})
            if on_event: on_event(calls[-1])
            messages.extend([{"role": "assistant", "content": output if isinstance(output, str) else json.dumps(output)}, {"role": "user", "content": f"Tool result: {result}"}])
        return {"answer": "Iteration limit reached.", "tool_calls": calls, "iterations": self.max_iterations}
