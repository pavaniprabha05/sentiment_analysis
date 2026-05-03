import sqlite3

conn = sqlite3.connect("results.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS results (
    text TEXT,
    aspect TEXT,
    sentiment TEXT,
    confidence REAL
)
""")

def insert_result(text, aspect, sentiment, confidence):
    cursor.execute(
        "INSERT INTO results VALUES (?, ?, ?, ?)",
        (text, aspect, sentiment, confidence)
    )
    conn.commit()