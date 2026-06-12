# AdaFace - Face Recognition System

A face recognition system built with AdaFace embeddings and PyTorch.

## Features

- **Face Detection**: Using OpenCV Cascade Classifiers
- **Face Recognition**: AdaFace IR-101 model for embedding generation
- **Database Creation**: Build face database from image folders
- **Real-time Recognition**: Webcam-based face recognition

## Project Structure

```
adaFace/
├── create_face_db.py          # Create face embeddings database
├── webcam_recognition.py      # Real-time face recognition from webcam
├── net.py                     # AdaFace network architecture
├── face_alignment/
│   └── mtcnn.py              # MTCNN face alignment
├── pretrained/
│   └── adaface_ir101_webface12m.ckpt   # Pre-trained model
└── trained_model/
    └── last-v1.ckpt          # Custom trained model
```

## Requirements

- Python 3.7+
- PyTorch
- OpenCV (cv2)
- NumPy
- PIL

## Installation

```bash
pip install torch torchvision torchaudio
pip install opencv-python
pip install numpy pillow
```

## Usage

### 1. Create Face Database

Organize your face images in `face_db/` folder:
```
face_db/
├── person1/
│   ├── image1.jpg
│   └── image2.jpg
└── person2/
    ├── image1.jpg
    └── image2.jpg
```

Then run:
```bash
python adaFace/create_face_db.py
```

This will generate `face_database.pkl` with face embeddings.

### 2. Run Real-time Recognition

```bash
python adaFace/webcam_recognition.py
```

Press `ESC` to exit.

## Model Details

- **Network**: ResNet-101 (IR-101)
- **Embedding Size**: 512
- **Input Size**: 112x112
- **Face Recognition Threshold**: 0.65

## License

MIT License
