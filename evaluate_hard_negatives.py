import os
import csv
import numpy as np
import sqlite3

def compute_cosine_distance(emb1, emb2):
    return float(1.0 - np.dot(emb1, emb2))

def evaluate_hard_negatives(db_path="face_data.sqlite", output_csv="hard_negative_report.csv"):
    if not os.path.exists(db_path):
        print(f"Database not found at {db_path}")
        return
        
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    # Read all embeddings
    try:
        c.execute('SELECT user_id, embedding FROM embeddings')
    except sqlite3.OperationalError:
        print("Embeddings table not found. Is the database initialized?")
        return
        
    rows = c.fetchall()
    conn.close()
    
    if not rows:
        print("No embeddings found in the database.")
        return
        
    embeddings_by_user = {}
    for user_id, emb_blob in rows:
        emb = np.frombuffer(emb_blob, dtype=np.float32)
        if user_id not in embeddings_by_user:
            embeddings_by_user[user_id] = []
        embeddings_by_user[user_id].append(emb)
        
    users = list(embeddings_by_user.keys())
    
    if len(users) < 2:
        print("Need at least 2 users to compute hard negatives.")
        return
        
    impostor_pairs = []
    
    for i in range(len(users)):
        user_a = users[i]
        embs_a = embeddings_by_user[user_a]
        
        for j in range(i + 1, len(users)):
            user_b = users[j]
            embs_b = embeddings_by_user[user_b]
            
            # Find the minimum distance (maximum similarity) between any of their embeddings
            min_dist = float('inf')
            
            for ea in embs_a:
                for eb in embs_b:
                    dist = compute_cosine_distance(ea, eb)
                    if dist < min_dist:
                        min_dist = dist
                        
            impostor_pairs.append({
                'Person_A': user_a,
                'Person_B': user_b,
                'Distance': min_dist,
                'Similarity': 1.0 - min_dist
            })
            
    # Sort by minimum distance (most similar first)
    impostor_pairs.sort(key=lambda x: x['Distance'])
    
    top_20 = impostor_pairs[:20]
    
    with open(output_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['Person_A', 'Person_B', 'Distance', 'Similarity'])
        writer.writeheader()
        writer.writerows(top_20)
        
    print(f"Successfully evaluated hard negatives. Report saved to {output_csv}")
    print("\nTop 5 Hardest Negatives:")
    for i, pair in enumerate(top_20[:5]):
        print(f"{i+1}. {pair['Person_A']} vs {pair['Person_B']} -> Dist: {pair['Distance']:.4f}, Sim: {pair['Similarity']:.4f}")

if __name__ == "__main__":
    # If the app stores db in the root
    evaluate_hard_negatives()
