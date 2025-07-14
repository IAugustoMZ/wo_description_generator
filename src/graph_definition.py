from src.graph_nodes_function import *
from langgraph.graph import StateGraph, END

def build_work_order_graph():
    graph = StateGraph(State)

    # add nodes to the graph
    graph.add_node("possible_symptoms_agent", possible_symptoms_agent)
    graph.add_node("possible_causes_agent", possible_causes_agent)
    graph.add_node("wo_description_agent", wo_description_agent)
    graph.add_node("spare_parts_agent", spare_parts_agent)
    graph.add_node("validate_work_order_agent", validate_work_order_against_failure_mode_agent)
    graph.add_node("validate_spare_parts_agent", validate_spare_parts_against_work_order_agent)

    # set entrypoint
    graph.set_entry_point('possible_symptoms_agent')

    # add edges between nodes
    graph.add_edge("possible_symptoms_agent", "possible_causes_agent")
    graph.add_edge("possible_causes_agent", "wo_description_agent")
    graph.add_edge("wo_description_agent", "spare_parts_agent")
    graph.add_edge("spare_parts_agent", "validate_work_order_agent")
    graph.add_conditional_edges("validate_work_order_agent", lambda s: 'validate_spare_parts_agent' if s['pass1'] else "wo_description_agent")
    graph.add_conditional_edges("validate_spare_parts_agent", lambda s: END if s['pass2'] else "spare_parts_agent")

    return graph.compile()