from langchain.tools import tool
from duckduckgo_search import DDGS
from src.data import failure_modes

@tool
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo."""
    ddgs = DDGS()
    results = list(ddgs.text(query, max_results=10))
    if not results:
        return "No results found."
    
    formatted_results = "\n".join([r['title'] + ": " + r['body'] for r in results])
    return f"Search results:\n{formatted_results}"

@tool
def get_failure_mode_info(equipment_category: str, equipment_class: str, failure_mode_code: str) -> str:
    """
    Get the description and examples for a given equipment category, equipment class, and failure mode code.
    Accepts equipment_category, equipment_class, and failure_mode_code as separate arguments.
    Converts equipment_category to lowercase.
    """
    if not equipment_category or not equipment_class or not failure_mode_code:
        return "All of 'equipment_category', 'equipment_class', and 'failure_mode_code' must be provided."
    equipment_category = equipment_category.lower()
    modes = failure_modes.get(equipment_category, {})
    if not modes:
        return f"Equipment class '{equipment_class}' not found in category '{equipment_category}'."
    mode = modes.get(failure_mode_code)
    if not mode:
        return f"Failure mode code '{failure_mode_code}' not found for equipment class '{equipment_class}' in category '{equipment_category}'."
    description = mode["description"]
    examples = mode["examples"]
    return f"Description: {description}\nExamples: {examples}"