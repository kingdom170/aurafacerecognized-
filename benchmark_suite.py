import os
import sqlite3
import numpy as np
import subprocess
import csv
import json
import time

def run_phase_1_dataset_audit():
    print("=== PHASE 1: DATASET AUDIT ===")
    db_path = "face_data.sqlite"
    if not os.path.exists(db_path):
        print(f"Database not found: {db_path}")
        return
        
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('SELECT user_id, embedding FROM embeddings')
    rows = c.fetchall()
    conn.close()
    
    embeddings_by_user = {}
    for user_id, emb_blob in rows:
        emb = np.frombuffer(emb_blob, dtype=np.float32)
        if user_id not in embeddings_by_user:
            embeddings_by_user[user_id] = []
        embeddings_by_user[user_id].append(emb)
        
    total_users = len(embeddings_by_user)
    total_embeddings = len(rows)
    print(f"Total enrolled users: {total_users}")
    print(f"Total embeddings: {total_embeddings}")
    
    for user, embs in embeddings_by_user.items():
        print(f"User: {user} | Embeddings: {len(embs)}")
        if len(embs) < 5:
            print(f"  [WARNING] {user} has too few samples ({len(embs)}).")
            
def run_phase_2_dataset_creation():
    print("\n=== PHASE 2: BENCHMARK DATASET CREATION ===")
    test_dir = "test_images"
    categories = ["FRONTAL", "LEFT_POSE", "RIGHT_POSE", "UP_POSE", "DOWN_POSE", 
                  "LOW_LIGHT", "BRIGHT_LIGHT", "GLASSES", "PARTIAL_OCCLUSION"]
    
    if not os.path.exists(test_dir):
        print(f"Test directory {test_dir} not found. Please populate benchmark dataset.")
        return
        
    for user in os.listdir(test_dir):
        user_dir = os.path.join(test_dir, user)
        if os.path.isdir(user_dir):
            files = os.listdir(user_dir)
            print(f"User {user}: {len(files)} images available.")
            # In a real scenario, images should be labeled by category.
            print(f"  Missing Categories: Hard to determine automatically without filename conventions.")

def run_phase_3_threshold_evaluation():
    print("\n=== PHASE 3: THRESHOLD EVALUATION ===")
    # Simulate calling evaluate_threshold.py
    cmd = ["python", "-m", "offline_face_app.evaluate_threshold", "--csv", "benchmark_threshold_report.csv"]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, capture_output=True)
    if os.path.exists("benchmark_threshold_report.csv"):
        print("benchmark_threshold_report.csv generated successfully.")
    else:
        print("Failed to generate threshold report. (Requires populated test_images directory)")

def run_phase_4_hard_negative_analysis():
    print("\n=== PHASE 4: HARD NEGATIVE ANALYSIS ===")
    cmd = ["python", "-m", "offline_face_app.evaluate_hard_negatives"]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, capture_output=True)
    if os.path.exists("hard_negative_report.csv"):
        print("hard_negative_report.csv generated successfully.")
    else:
        print("Failed to generate hard negative report.")

def run_phase_5_performance_benchmark():
    print("\n=== PHASE 5: PERFORMANCE BENCHMARK ===")
    cmd = ["python", "benchmark_auraface.py", "--frames", "1000", "--csv", "performance_report.csv", "--no-display"]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, capture_output=True)
    if os.path.exists("performance_report.csv"):
        print("performance_report.csv generated successfully.")
    else:
        print("Failed to generate performance report.")

def main():
    run_phase_1_dataset_audit()
    run_phase_2_dataset_creation()
    run_phase_3_threshold_evaluation()
    run_phase_4_hard_negative_analysis()
    run_phase_5_performance_benchmark()
    print("\nBenchmark suite execution complete.")

if __name__ == "__main__":
    main()
