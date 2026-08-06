import sqlite3

def save_to_local_database(data):
    # Connects to a local file named 'patents.db' or creates it if missing
    conn = sqlite3.connect("patents.db")
    cursor = conn.cursor()
    
    # Create structured layout table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS processed_patents (
            id TEXT PRIMARY KEY,
            title TEXT,
            inventors TEXT,
            searcher TEXT,
            domain TEXT,
            summary TEXT
        )
    ''')
    
    # Insert extracted values smoothly
    cursor.execute('''
        INSERT OR REPLACE INTO processed_patents (id, title, inventors, searcher, domain, summary)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (data['id'], data['title'], data['inventors'], data['searcher'], data.get('domain', 'Non spécifié'), data['summary']))
    
    conn.commit()
    conn.close()
