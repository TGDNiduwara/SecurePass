import cv2
import numpy as np
from mtcnn import MTCNN

class FaceDetector:
    def __init__(self):
        print("Loading MTCNN Face Detector...")
        self.detector = MTCNN()
        print("MTCNN loaded.")

    def extract_face(self, image_array):
        """
        Finds the largest face in an image, crops it, and resizes to 160x160.
        
        Args:
            image_array: Numpy array (OpenCV image)
            
        Returns:
            face_crop: 160x160 numpy array (or None if no face found)
            box: The bounding box coordinates [x, y, w, h] (or None)
        """
        if image_array is None:
            return None, None
            
        # MTCNN expects RGB, but OpenCV uses BGR. Convert it.
        image_rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        results = self.detector.detect_faces(image_rgb)
        
        if not results:
            return None, None
            
        # If multiple faces, pick the one with the largest area (closest/main user)
        # result['box'] = [x, y, width, height]
        largest_face = max(results, key=lambda x: x['box'][2] * x['box'][3])
        x, y, w, h = largest_face['box']
        
        # Add a margin? (Optional, sometimes helps)
        # Ensure we don't go out of bounds (negative indices)
        x, y = max(0, x), max(0, y)
        
        # Crop the face
        face_crop = image_rgb[y:y+h, x:x+w]
        
        # Resize to 160x160 (Model Requirement)
        # We use Inter_Area for shrinking, Inter_Cubic for zooming. 
        # Usually linear is fine for this size.
        face_crop = cv2.resize(face_crop, (160, 160))
        
        return face_crop, [x, y, w, h]

    def draw_box(self, image, box, color=(0, 255, 0)):
        """Draws a rectangle on the image for visualization."""
        x, y, w, h = box
        cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
        return image