# 🔒 SecurePass: One-Shot Face Entry System

**SecurePass** is a biometric access control system designed for smart infrastructure. It uses **One-Shot Learning** to identify authorized personnel without needing to retrain the neural network for every new employee.



## 🚀 Features
* **One-Shot Enrollment:** Register a new user with a single photo.
* **Deep Learning Core:** Uses **FaceNet (Inception-ResNet v1)** to generate 512-dimensional embeddings.
* **Liveness Detection Logic:** Calculates Euclidean distance between live faces and the database.
* **Smart Dashboard:** A Streamlit-based admin panel for guards to monitor access and register users.

## 🛠️ Tech Stack
* **Language:** Python 3.12
* **Model:** TensorFlow/Keras (FaceNet pre-trained on VGGFace2)
* **Detection:** MTCNN (Multi-task Cascaded Convolutional Networks)
* **Interface:** Streamlit
* **Package Manager:** `uv`

## 📂 Project Structure
```text
SecurePass/
├── src/
│   ├── app/
│   │   └── dashboard.py       # Streamlit GUI for the Security Guard
│   ├── db/
│   │   └── identity_manager.py # Handles JSON database & Registration
│   ├── models/
│   │   └── encoder.py         # FaceNet wrapper (Image -> Vectors)
│   └── processing/
│       └── detector.py        # MTCNN wrapper (Finds & Crops faces)
├── faces_db.json              # Local vector database (Git ignored)
├── pyproject.toml             # Dependencies
└── README.md