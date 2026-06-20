import os
import csv
import sqlite3
import numpy as np

def evaluate_hard_negatives():
    db_path = "face_data.sqlite"
    if not os.path.exists(db_path):
        # Maybe it's run from inside offline_face_app
        db_path = os.path.join(os.path.dirname(__file__), "..", "face_data.sqlite")
        if not os.path.exists(db_path):
            print(f"Database not found at {db_path}")
            return

    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    try:
        c.execute('SELECT user_id, embedding FROM embeddings')
    except sqlite3.OperationalError:
        print("Embeddings table not found. Is the database initialized?")
        return
        
    rows = c.fetchall()
    conn.close()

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
            
            min_dist = float('inf')
            for ea in embs_a:
                for eb in embs_b:
                    dist = float(1.0 - np.dot(ea, eb))
                    if dist < min_dist:
                        min_dist = dist
                        
            impostor_pairs.append({
                'user_a': user_a,
                'user_b': user_b,
                'distance': min_dist
            })

    impostor_pairs.sort(key=lambda x: x['distance'])
    top_20 = impostor_pairs[:20]

    output_csv = "hard_negative_report.csv"
    with open(output_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['user_a', 'user_b', 'distance'])
        writer.writeheader()
        writer.writerows(top_20)

    print(f"Successfully evaluated hard negatives. Report saved to {output_csv}")
    print("\nTop Hardest Negatives Summary:")
    for i, pair in enumerate(top_20[:5]):
        print(f"{i+1}. {pair['user_a']} vs {pair['user_b']} -> Dist: {pair['distance']:.4f}")

if __name__ == "__main__":
    evaluate_hard_negatives()
