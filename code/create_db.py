import sqlite3

conn = sqlite3.connect("data.db")
conn.execute("""
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT,
    product TEXT,
    review TEXT,
    sentiment TEXT,
    helpfulness REAL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")
conn.commit()
conn.close()
print("Database created successfully!")
