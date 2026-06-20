import sqlite3
import numpy as np
import csv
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
    db_path = "face_data.sqlite"
    user_embeddings = load_embeddings(db_path)

    if not user_embeddings:
        print("No embeddings loaded. Exiting.")
        return

    # Compute L2-normalized centroids
    centroids = {}
    for user, embs in user_embeddings.items():
        mean_emb = np.mean(embs, axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        centroids[user] = mean_emb

    # Sort users for consistent matrix layout
    users = sorted(list(centroids.keys()))
    num_users = len(users)

    if num_users == 0:
        print("No users found.")
        return

    # Initialize and compute the similarity matrix
    sim_matrix = np.zeros((num_users, num_users))
    max_sim = -1.0
    highest_pair = ("", "")

    for i in range(num_users):
        for j in range(num_users):
            # Compute cosine similarity
            sim = float(np.dot(centroids[users[i]], centroids[users[j]]))
            sim_matrix[i, j] = sim
            
            # Track highest off-diagonal similarity
            if i != j and sim > max_sim:
                max_sim = sim
                highest_pair = (users[i], users[j])

    # Print matrix formatting
    print(f"\n{'':<15}", end="")
    for user in users:
        print(f"{user[:8]:>8}", end=" ")
    print()

    for i in range(num_users):
        print(f"{users[i][:13]:<15}", end="")
        for j in range(num_users):
            print(f"{sim_matrix[i, j]:>8.2f}", end=" ")
        print()

    # Save to similarity_matrix.csv
    csv_file = "similarity_matrix.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Header row with a blank first cell
        writer.writerow([""] + users)
        
        # Data rows
        for i in range(num_users):
            row = [users[i]] + [f"{sim_matrix[i, j]:.4f}" for j in range(num_users)]
            writer.writerow(row)

    print(f"\nMatrix successfully saved to {csv_file}")
    
    # Highlight the highest off-diagonal similarity
    if max_sim != -1.0:
        print(f"\n[ HIGHEST SIMILARITY ] {highest_pair[0]} & {highest_pair[1]} -> Similarity: {max_sim:.4f}")

if __name__ == "__main__":
    main()
