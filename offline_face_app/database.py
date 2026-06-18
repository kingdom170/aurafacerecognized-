import sqlite3
import json
import os
import numpy as np
import hnswlib

class FaceDatabase:
    def __init__(self, db_path="face_data.sqlite", index_path="face_index.bin", dim=512):
        self.db_path = db_path
        self.index_path = index_path
        self.dim = dim
        
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()
        
        self.index = hnswlib.Index(space='cosine', dim=self.dim)
        
        # Mapping from hnsw integer ID to string User ID
        self.id_to_user = {}
        self.current_max_id = 0
        
        if os.path.exists(self.index_path):
            self.index.load_index(self.index_path, max_elements=100000)
            self._load_mappings()
        else:
            self.index.init_index(max_elements=100000, ef_construction=200, M=16)

    def _init_db(self):
        c = self.conn.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
        ''')
        self.conn.commit()

    def _load_mappings(self):
        c = self.conn.cursor()
        c.execute('SELECT id, user_id FROM embeddings')
        for row in c.fetchall():
            int_id, user_id = row
            self.id_to_user[int_id] = user_id
            if int_id > self.current_max_id:
                self.current_max_id = int_id

    def enroll(self, user_id: str, embedding: np.ndarray):
        if embedding.shape[0] != self.dim:
            raise ValueError(f"Embedding must be {self.dim}d")
            
        self.current_max_id += 1
        int_id = self.current_max_id
        
        c = self.conn.cursor()
        c.execute('INSERT INTO embeddings (id, user_id, embedding) VALUES (?, ?, ?)',
                  (int_id, user_id, embedding.tobytes()))
        self.conn.commit()
        
        self.id_to_user[int_id] = user_id
        self.index.add_items(np.expand_dims(embedding, axis=0), np.array([int_id]))
        self.index.save_index(self.index_path)

    def search(self, embedding: np.ndarray, k=1, threshold=0.20):
        """
        threshold = maximum cosine distance (1 - cosine_similarity).
        Threshold of 0.20 roughly corresponds to > 0.80 cosine similarity.
        """
        if self.index.element_count == 0:
            return None, 0.0
            
        labels, distances = self.index.knn_query(np.expand_dims(embedding, axis=0), k=k)
        
        best_label = labels[0][0]
        best_dist = distances[0][0]
        
        if best_dist > threshold:
            return None, 1.0 - best_dist
            
        user_id = self.id_to_user.get(best_label, "Unknown")
        return user_id, 1.0 - best_dist # Return similarity
