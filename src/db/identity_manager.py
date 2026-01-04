import os
import json
import numpy as np
import cv2
from src.models.encoder import FaceEncoder
from src.processing.detector import FaceDetector

DB_FILE = "faces_db.json"

class IdentityManager:
    def __init__(self):
        self.encoder = FaceEncoder()
        self.detector = FaceDetector()
        self.known_faces = self.load_db()

    def load_db(self):
        """Load the user database from a JSON file."""
        if not os.path.exists(DB_FILE):
            return {}
        
        try:
            with open(DB_FILE, "r") as f:
                data = json.load(f)
                # Convert lists back to numpy arrays if needed later, 
                # but JSON stores them as lists which is fine for storage.
                return data
        except Exception as e:
            print(f"Error loading DB: {e}")
            return {}

    def save_db(self):
        """Save the current known faces to JSON."""
        with open(DB_FILE, "w") as f:
            json.dump(self.known_faces, f, indent=4)
        print(f"Database saved to {DB_FILE}")

    def register_user(self, name, image_path):
        """
        1. Load image.
        2. Detect face.
        3. Encode face.
        4. Save to DB.
        """
        print(f"Attempting to register: {name}")
        
        # Load the image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not read {image_path}")
            return False

        # Detect face
        face_crop, _ = self.detector.extract_face(img)
        if face_crop is None:
            print("Error: No face detected in the image.")
            return False

        # Get Embedding (512 vectors)
        embedding = self.encoder.get_embedding(face_crop)
        
        # Store in dictionary (convert numpy array to list for JSON compatibility)
        self.known_faces[name] = embedding.tolist()
        
        # Save to disk
        self.save_db()
        print(f"User '{name}' registered successfully!")
        return True

if __name__ == "__main__":
    # Test Registration
    manager = IdentityManager()
    
    # Try to register the Einstein image we downloaded
    manager.register_user("Albert_Einstein", "test_face.jpg")