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
        
        # In-memory storage for prototype averaging
        self.user_embs_cache = {}
        self.prototypes = {}
        
        if os.path.exists(self.index_path):
            self.index.load_index(self.index_path, max_elements=100000)
            self.index.set_ef(50)          # Improvement #1: higher recall (was default ~10)
            self._load_mappings()
        else:
            self.index.init_index(max_elements=100000, ef_construction=200, M=16)
            self.index.set_ef(50)          # Improvement #1: apply on fresh index too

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
        c.execute('SELECT id, user_id, embedding FROM embeddings')
        for row in c.fetchall():
            int_id, user_id, emb_blob = row
            self.id_to_user[int_id] = user_id
            if int_id > self.current_max_id:
                self.current_max_id = int_id
                
            emb = np.frombuffer(emb_blob, dtype=np.float32)
            if user_id not in self.user_embs_cache:
                self.user_embs_cache[user_id] = []
            self.user_embs_cache[user_id].append(emb)
            
        self._recompute_all_prototypes()

    def _recompute_all_prototypes(self):
        for user_id, embs in self.user_embs_cache.items():
            self._update_prototype(user_id)

    def _update_prototype(self, user_id: str):
        if user_id not in self.user_embs_cache or not self.user_embs_cache[user_id]:
            return
        embs = self.user_embs_cache[user_id]
        mean_emb = np.mean(embs, axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        self.prototypes[user_id] = mean_emb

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
        
        # Update memory structures for prototype
        if user_id not in self.user_embs_cache:
            self.user_embs_cache[user_id] = []
        self.user_embs_cache[user_id].append(embedding)
        self._update_prototype(user_id)

    def search(self, embedding: np.ndarray, k: int = 5, threshold: float = 0.20):
        if self.index.element_count == 0:
            return "Unknown", 0.0, 1.0

        k_actual = min(k, self.index.element_count)
        labels, distances = self.index.knn_query(
            np.expand_dims(embedding, axis=0), k=k_actual
        )

        user_scores = {}
        user_min_dist = {}
        
        for i in range(k_actual):
            dist = float(distances[0][i])
            label = int(labels[0][i])
            candidate_user = self.id_to_user.get(label, "Unknown")
            
            if candidate_user == "Unknown":
                continue
                
            weight = 1.0 / (dist + 1e-6)
            
            if candidate_user not in user_scores:
                user_scores[candidate_user] = 0.0
                user_min_dist[candidate_user] = dist
                
            user_scores[candidate_user] += weight
            if dist < user_min_dist[candidate_user]:
                user_min_dist[candidate_user] = dist
                
        if not user_scores:
            return "Unknown", 0.0, 1.0
            
        best_user = max(user_scores.keys(), key=lambda u: (user_scores[u], -user_min_dist[u]))
        best_dist = user_min_dist[best_user]
        similarity = 1.0 - best_dist

        if best_dist > threshold:
            return "Unknown", similarity, best_dist
            
        return best_user, similarity, best_dist
