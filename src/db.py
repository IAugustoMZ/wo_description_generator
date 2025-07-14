import sqlite3

def init_db():
    conn = sqlite3.connect('work_orders.db')
    cursor = conn.cursor()
    
    # Create the work_orders table if it doesn't exist
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS work_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            failure_mode TEXT NOT NULL,
            description TEXT NOT NULL,
            equipment_class TEXT NOT NULL
        )
    """)
    
    conn.commit()

    # Create the spare_parts table if it doesn't exist
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS spare_parts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            work_order_id INTEGER NOT NULL,
            part_name TEXT NOT NULL,
            FOREIGN KEY (work_order_id) REFERENCES work_orders (id)
        )
    """)

    conn.close()

def save_work_order(failure_mode, description, equipment_class, spare_parts):
    conn = sqlite3.connect('work_orders.db')
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO work_orders (failure_mode, description, equipment_class)
        VALUES (?, ?, ?)
    """, (failure_mode, description, equipment_class))

    id = cursor.lastrowid
    
    # Assuming spare_parts is a list of strings
    for part in spare_parts:
        cursor.execute("""
            INSERT INTO spare_parts (work_order_id, part_name)
            VALUES (?, ?)
        """, (id, part))
    
    conn.commit()
    conn.close()