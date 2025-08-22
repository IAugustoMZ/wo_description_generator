import sys
import time
import traceback
sys.path.append("/app/")  # Adjust the path to include the src directory
from src.db import save_work_order  # Added import
from src.graph_nodes_function import State
from src.graph_definition import build_work_order_graph
from src.data import equipment_class_codes, failure_modes, failure_mode_options

def generate_work_orders(n_per_mode=1, sleep_time=0):
    """
    Generate N synthetic work orders for each failure mode in each equipment class/category.
    If an error occurs during generation, it will be logged and the process will continue.
    """
    total_generated = 0
    errors = []

    for eq_category in equipment_class_codes:
        if eq_category.lower() != "rotating":
            continue
        eq_classes = equipment_class_codes[eq_category]
        for eq_class, class_code in eq_classes:
            # Only process compressors with code "CO"
            if class_code != "CO":
                continue
            # Get all failure modes for this category/class
            fm_dict = failure_modes[eq_category.lower()]
            for fm_code, fm_data in fm_dict.items():
                if class_code not in fm_data["equipment_class_codes"]:
                    continue
                fm_desc = failure_mode_options.get(fm_code, fm_code)
                failure_mode = fm_desc
                for i in range(n_per_mode):
                    try:
                        state: State = {
                            "wo_desc": "",
                            "parts": [],
                            "possible_symptoms": [],
                            "possible_causes": [],
                            "failure_mode": failure_mode,
                            "failure_mode_code": fm_code,
                            "equipment_class": eq_class,
                            "equipment_category": eq_category,
                            "pass1": False,
                            "pass1_comments": "None",
                            "pass2": False,
                            "pass2_comments": "None",
                        }
                        graph = build_work_order_graph()
                        start_time = time.time()
                        result = graph.invoke(state)
                        elapsed = time.time() - start_time

                        # Save to database
                        save_work_order(failure_mode=failure_mode, equipment_class=eq_class, description=result['wo_desc'], spare_parts=result['parts'])

                        print(f"\n[{eq_category} / {eq_class} / {fm_code}] Sample {i+1}/{n_per_mode}")
                        print(f"Description: {result['wo_desc']}")
                        print(f"Spare Parts: {result['parts'] if result['parts'] else 'None'}")
                        print(f"Generation Time: {elapsed:.3f} seconds")
                        total_generated += 1
                        if sleep_time > 0:
                            time.sleep(sleep_time)
                    except Exception as e:
                        print(f"Error generating work order for [{eq_category} / {eq_class} / {fm_code}] Sample {i+1}: {e}", file=sys.stderr)
                        traceback.print_exc()
                        errors.append((eq_category, eq_class, fm_code, i+1, str(e)))
                        continue

    print(f"\nTotal work orders generated: {total_generated}")
    if errors:
        print(f"\nErrors encountered: {len(errors)}")
        for err in errors:
            print(f"  - {err}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic work orders for all failure modes.")
    parser.add_argument("-n", "--num", type=int, default=1, help="Number of samples per failure mode (default: 1)")
    parser.add_argument("--sleep", type=float, default=0, help="Seconds to sleep between generations (default: 0)")
    args = parser.parse_args()
    generate_work_orders(n_per_mode=args.num, sleep_time=args.sleep)