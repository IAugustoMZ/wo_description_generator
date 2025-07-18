import time
from src.data import *
import streamlit as st
from src.db import init_db, save_work_order
from src.graph_nodes_function import State
from src.graph_definition import build_work_order_graph


# Initialize the database
init_db()


st.title("🛠️ Work Order Data Generator")
st.write("This app generates synthetic work order data for testing purposes.")
st.sidebar.header("Settings")

eq_categories = st.sidebar.selectbox(
    "Equipment Category",
    list(equipment_class_codes.keys())
)

eq_class = st.sidebar.selectbox(
    "Equipment Class",
    [item[0] for item in equipment_class_codes[eq_categories]]
)
# Get the class code for the selected equipment class
class_code = next(item[1] for item in equipment_class_codes[eq_categories] if item[0] == eq_class)

# Get possible failure modes for the selected class code
fm_list = [
    (fm_code, failure_mode_options.get(fm_code, fm_code))
    for fm_code, fm_data in failure_modes[eq_categories.lower()].items()
    if class_code in fm_data["equipment_class_codes"]
]
fm = st.sidebar.selectbox(
    "Failure Mode",
    [f"{code} - {desc}" for code, desc in fm_list]
)
n_to_generate = st.sidebar.number_input(
    "Number of Work Orders to Generate",
    min_value=1,
    max_value=1000,
    value=1,
    step=1
)

if st.sidebar.button("Generate Work Orders"):
    # Initialize the state with default values
    fm_parts = fm.split(" - ")
    if len(fm_parts) > 2:
        failure_mode = " - ".join(fm_parts[1:])
    else:
        failure_mode = fm_parts[1]
    state: State = {
        "wo_desc": "",
        "parts": [],
        "possible_symptoms": [],
        "possible_causes": [],
        "failure_mode": failure_mode,
        "failure_mode_code": fm_parts[0],
        "equipment_class": eq_class,
        "equipment_category": eq_categories,
        "pass1": False,
        "pass1_comments": "None",
        "pass2": False,
        "pass2_comments": "None",
    }

    # Build the work order generation graph
    graph = build_work_order_graph()

    # Run the graph to generate work orders
    for _ in range(n_to_generate):
        with st.spinner("Generating work order..."):
            
            start_time = time.time()
            result = graph.invoke(state)
            elapsed = time.time() - start_time

            st.write(f"Generated Work Order Description: {result['wo_desc']}")
            st.write(f"⏱️ Generation Time: {elapsed:.3f} seconds")
            if result['parts']:
                st.markdown("**Spare Parts:**")
                st.markdown("\n".join([f"- {part}" for part in result['parts']]))
            else:
                st.markdown("**Spare Parts:** None")

            st.markdown("---")

            try:
                # Save the work order to the database
                save_work_order(
                    failure_mode=result['failure_mode'],
                    description=result['wo_desc'],
                    equipment_class=result['equipment_class'],
                    spare_parts=result['parts']
                )
                st.success("Work order saved to the database.")
            except Exception as e:
                st.error(f"Error saving work order: {e}")

            time.sleep(5)  # Simulate some delay for the next iteration
