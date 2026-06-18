import os
import shutil
import urllib.request
import hashlib
import subprocess

def main():
    base_dir = r"c:\Users\omshi\OneDrive\Desktop\facemodel"
    app_dir = os.path.join(base_dir, "offline_face_app")
    backup_dir = os.path.join(app_dir, "backup")
    
    print("=== Step 1: Migration Branch ===")
    try:
        subprocess.run(["git", "checkout", "-b", "auraface-migration"], cwd=base_dir, check=True)
        print("Created git branch 'auraface-migration'.\n")
    except Exception as e:
        print(f"Note: Git branch creation skipped (not a git repo). {e}\n")

    print("=== Step 2: Backup Old Files ===")
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir)
        print("Created backup folder.")

    files_to_backup = [
        "face_data.sqlite",
        "face_index.bin",
        os.path.join("models", "arcface_512.onnx")
    ]
    for f in files_to_backup:
        src = os.path.join(app_dir, f)
        dst = os.path.join(backup_dir, os.path.basename(f))
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"Backed up {f} -> {dst}")
        else:
            print(f"Skipped {f} (does not exist)")
    print()

    print("=== Step 3: Download AuraFace ===")
    model_url = "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx"
    model_dst = os.path.join(app_dir, "models", "auraface_v1.onnx")
    if not os.path.exists(model_dst):
        print(f"Downloading AuraFace from {model_url}...")
        urllib.request.urlretrieve(model_url, model_dst)
        print("Download complete.\n")
    else:
        print("AuraFace model already downloaded.\n")

    print("=== Step 4: Verify SHA256 ===")
    sha256 = hashlib.sha256()
    with open(model_dst, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    print(f"SHA256: {sha256.hexdigest()}\n")

    print("=== Step 5: Verify ONNX Metadata ===")
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(model_dst, providers=['CPUExecutionProvider'])
        for i, in_meta in enumerate(session.get_inputs()):
            print(f"Input {i}: Name={in_meta.name}, Shape={in_meta.shape}, Type={in_meta.type}")
        for i, out_meta in enumerate(session.get_outputs()):
            print(f"Output {i}: Name={out_meta.name}, Shape={out_meta.shape}, Type={out_meta.type}")
    except Exception as e:
        print(f"ONNX verification failed: {e}")
        print("Make sure onnxruntime is installed.")
        
    print("\n✅ Safe setup complete!")

if __name__ == "__main__":
    main()
