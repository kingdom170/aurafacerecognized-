
import os
import cv2
import torch
import pickle
import numpy as np
import net

# ---------------------------
# Load AdaFace Model
# ---------------------------

CKPT = r"trained_model/last-v1.ckpt"

model = net.build_model("ir_101")

state = torch.load(
    CKPT,
    map_location="cpu"
)

model_state = {
    k[6:]: v
    for k, v in state["state_dict"].items()
    if k.startswith("model.")
}

model.load_state_dict(model_state)
model.eval()

# ---------------------------
# Face Detector
# ---------------------------

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# ---------------------------
# Preprocess
# ---------------------------

def preprocess(img):

    img = cv2.resize(
        img,
        (112, 112)
    )

    img = img[:, :, ::-1].astype(np.float32)

    img = (
        img / 255.0 - 0.5
    ) / 0.5

    img = torch.tensor(
        img.transpose(2, 0, 1)
    ).unsqueeze(0).float()

    return img

# ---------------------------
# Create Database
# ---------------------------

db = {}

face_db_path = "face_db"

for person in os.listdir(face_db_path):

    person_path = os.path.join(
        face_db_path,
        person
    )

    if not os.path.isdir(person_path):
        continue

    embeddings = []

    for file in os.listdir(person_path):

        if not file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        img_path = os.path.join(
            person_path,
            file
        )

        img = cv2.imread(img_path)

        if img is None:
            continue

        # -----------------------
        # Detect Face
        # -----------------------

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        if len(faces) == 0:

            print(
                f"No face found: {file}"
            )

            continue

        # Take largest face
        x, y, w, h = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        face = img[
            y:y+h,
            x:x+w
        ]

        tensor = preprocess(face)

        with torch.no_grad():

            emb, norm = model(
                tensor
            )

        embeddings.append(
            emb.squeeze().numpy()
        )

        print(
            f"Processed: {file}"
        )

    if len(embeddings) > 0:

        db[person] = embeddings

        print(
            f"Saved {len(embeddings)} embeddings for {person}"
        )

# ---------------------------
# Save Database
# ---------------------------

with open(
    "face_database.pkl",
    "wb"
) as f:

    pickle.dump(
        db,
        f
    )

print("\nDatabase Created Successfully!")
print("Persons:", list(db.keys()))
