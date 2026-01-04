import cv2
import time
import numpy as np
from src.db.identity_manager import IdentityManager
from src.processing.detector import FaceDetector

# HYPERPARAMETERS
# How close must the match be? Lower = Stricter.
# For 512-dim FaceNet, 0.9 to 1.0 is usually a good balance.
THRESHOLD = 0.9 

class SecureGate:
    def __init__(self):
        print("Initializing SecureGate Systems...")
        self.manager = IdentityManager()
        self.detector = FaceDetector()
        print("System Ready.")

    def verify_identity(self, observed_embedding):
        """
        Compare the observed face against ALL users in the DB.
        Returns: (best_match_name, distance)
        """
        best_dist = float('inf')
        best_name = "Unknown"

        for name, db_embedding in self.manager.known_faces.items():
            # Calculate Euclidean Distance
            # dist = sqrt(sum((a - b)^2))
            db_embedding = np.array(db_embedding)
            dist = np.linalg.norm(observed_embedding - db_embedding)
            
            if dist < best_dist:
                best_dist = dist
                best_name = name

        return best_name, best_dist

    def start_monitoring(self, source=0):
        """
        Starts the video loop.
        source: 0 for Webcam, or a filename string for video file/image.
        """
        # If source is an image, we handle it differently (simulate a stream)
        is_static_image = False
        if isinstance(source, str) and (source.endswith('.jpg') or source.endswith('.png')):
            is_static_image = True
            frame_static = cv2.imread(source)
            if frame_static is None:
                print("Error: Could not read source image.")
                return

        cap = None
        if not is_static_image:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"Error: Could not open video source {source}")
                return

        print("--- SECURE GATE ACTIVE (Press 'q' to quit) ---")
        
        while True:
            # 1. Get Frame
            if is_static_image:
                frame = frame_static.copy() # Work on a copy
                time.sleep(0.1) # Simulate 10 FPS
            else:
                ret, frame = cap.read()
                if not ret:
                    print("Video stream ended.")
                    break

            # 2. Detect Face
            face_crop, box = self.detector.extract_face(frame)

            if face_crop is not None:
                # 3. Get Embedding
                # We access the encoder inside the manager to reuse the loaded model
                current_embedding = self.manager.encoder.get_embedding(face_crop)

                # 4. Verification Logic
                name, dist = self.verify_identity(current_embedding)

                # 5. Decision
                if dist < THRESHOLD:
                    # ACCESS GRANTED
                    color = (0, 255, 0) # Green
                    label = f"UNLOCK: {name} ({dist:.2f})"
                else:
                    # ACCESS DENIED
                    color = (0, 0, 255) # Red
                    label = f"DENIED: Unknown ({dist:.2f})"

                # 6. Visualization
                self.detector.draw_box(frame, box, color)
                # Put text above the box
                x, y, w, h = box
                cv2.putText(frame, label, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Show the feed
            # NOTE: cv2.imshow often fails in WSL2 without XServer. 
            # If this fails, we will print the status to terminal instead.
            try:
                cv2.imshow("SecurePass Gate", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            except Exception:
                # Fallback for WSL2 headless mode: Print status to console
                if face_crop is not None:
                    print(f"STATUS: {label}")
                else:
                    print("STATUS: Scanning...")

        if cap:
            cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    gate = SecureGate()
    # Defaults to "test_face.jpg" for testing logic if webcam fails
    gate.start_monitoring("test_face.jpg")