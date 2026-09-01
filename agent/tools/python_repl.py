from langchain_core.tools import tool


@tool
def python_repl(code: str) -> str:
    """
    Execute Python code and return the result.

    Args:
        code: Python code to execute.

    Returns:
        Output or result produced by the code.
    """

    try:
        if not code.strip():
            return "Error: Python code cannot be empty."

        namespace = {}

        exec(
            code,
            {"__builtins__": __builtins__},
            namespace,
        )

        if "result" in namespace:
            return str(namespace["result"])

        return "Python code executed successfully."

    except Exception as exc:
        return f"Error executing Python code: {exc}"
