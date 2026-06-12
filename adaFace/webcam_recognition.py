
import cv2
import torch
import pickle
import numpy as np
import net

# -----------------------------
# Load Model
# -----------------------------

CKPT = r"trained_model/last-v1.ckpt"    

model = net.build_model("ir_101")

state = torch.load(CKPT, map_location="cpu")

model_state = {
    k[6:]: v
    for k, v in state["state_dict"].items()
    if k.startswith("model.")   
}

model.load_state_dict(model_state)
model.eval()

# -----------------------------
# Load Face Database
# -----------------------------

with open("face_database.pkl", "rb") as f:
    database = pickle.load(f)

print("Known Persons:", list(database.keys()))

# -----------------------------
# Preprocess
# -----------------------------

def preprocess(face):

    face = cv2.resize(face, (112, 112))

    face = face[:, :, ::-1].astype(np.float32)

    face = (face / 255.0 - 0.5) / 0.5

    face = torch.tensor(
        face.transpose(2, 0, 1)
    ).unsqueeze(0).float()

    return face


def cosine_similarity(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )


# -----------------------------
# Face Detector
# -----------------------------

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# -----------------------------
# Webcam Loop
# -----------------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=8,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        if w < 80 or h < 80:
            continue

        face = frame[y:y+h, x:x+w]

        try:

            tensor = preprocess(face)

            with torch.no_grad():
                emb, norm = model(tensor)

            emb = emb.squeeze().numpy()

            best_name = "Unknown"
            best_score = -1

            for name, person_embeddings in database.items():
                person_best = -1

                for db_emb in person_embeddings:
                    score = cosine_similarity(
                        emb,
                        db_emb
                    )

                    person_best = max(
                        person_best,
                        score
                    )

                print(f"{name}: {person_best:.4f}")

                if person_best > best_score:
                    best_score = person_best
                    best_name = name

            # Threshold
            if best_score < 0.75:
                best_name = "Unknown"

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"{best_name} {best_score:.2f}",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )

        except Exception as e:
            print(e)

    cv2.imshow(
        "AdaFace Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

