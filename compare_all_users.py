import sqlite3
import numpy as np
import csv
import itertools
import os

def load_embeddings(db_path):
    if not os.path.exists(db_path):
        print(f"Database not found at {db_path}")
        return {}

    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    try:
        c.execute("SELECT user_id, embedding FROM embeddings")
    except sqlite3.OperationalError:
        print("Table 'embeddings' not found.")
        conn.close()
        return {}
        
    rows = c.fetchall()
    conn.close()

    user_embeddings = {}
    for user_id, emb_blob in rows:
        emb = np.frombuffer(emb_blob, dtype=np.float32)
        if user_id not in user_embeddings:
            user_embeddings[user_id] = []
        user_embeddings[user_id].append(emb)

    return user_embeddings

def main():
    # Database path
    db_path = "face_data.sqlite"
    user_embeddings = load_embeddings(db_path)

    if not user_embeddings:
        print("No embeddings loaded. Exiting.")
        return

    # 3 & 4. Compute the centroid (mean embedding) for each user and L2-normalize
    centroids = {}
    for user, embs in user_embeddings.items():
        mean_emb = np.mean(embs, axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        centroids[user] = mean_emb

    users = list(centroids.keys())
    
    if len(users) < 2:
        print("Need at least 2 users to compute similarities.")
        return

    # 5. Compute cosine similarity and cosine distance between every pair of users
    pairs = []
    for u1, u2 in itertools.combinations(users, 2):
        c1 = centroids[u1]
        c2 = centroids[u2]
        
        # Since vectors are L2-normalized, dot product equals cosine similarity
        sim = float(np.dot(c1, c2))
        dist = 1.0 - sim
        
        pairs.append({
            'User_A': u1,
            'User_B': u2,
            'Similarity': sim,
            'Distance': dist
        })

    # 7. Sort by highest similarity (lowest distance)
    pairs.sort(key=lambda x: x['Distance'])

    # 8. Save results to similarity_report.csv
    csv_file = "similarity_report.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['User_A', 'User_B', 'Similarity', 'Distance'])
        writer.writeheader()
        writer.writerows(pairs)

    print(f"Results successfully saved to {csv_file}")
    
    # 9. Print the 20 most similar pairs
    print("\n--- TOP 20 MOST SIMILAR PAIRS ---")
    print(f"{'User_A':<20} | {'User_B':<20} | {'Similarity':<10} | {'Distance':<10} | {'Risk'}")
    print("-" * 85)
    
    for pair in pairs[:20]:
        u1 = pair['User_A']
        u2 = pair['User_B']
        sim = pair['Similarity']
        dist = pair['Distance']
        
        # 10. Highlight pairs where distance < 0.40 as HIGH RISK
        risk = "HIGH RISK" if dist < 0.40 else ""
        
        print(f"{u1:<20} | {u2:<20} | {sim:<10.4f} | {dist:<10.4f} | {risk}")

if __name__ == "__main__":
    main()
