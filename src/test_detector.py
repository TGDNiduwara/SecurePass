import cv2
from processing.detector import FaceDetector

def test_on_image(image_path):
    detector = FaceDetector()
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    print(f"Original Image Shape: {img.shape}")
    
    # Run detection
    face_crop, box = detector.extract_face(img)
    
    if face_crop is not None:
        print(f"Face Found! Box: {box}")
        print(f"Cropped Output Shape: {face_crop.shape} (Should be 160, 160, 3)")
        
        # Save the crop so we can look at it
        # Convert back to BGR for OpenCV saving
        face_bgr = cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR)
        cv2.imwrite("debug_crop.jpg", face_bgr)
        print("Saved cropped face to 'debug_crop.jpg'")
    else:
        print("No face detected.")

if __name__ == "__main__":
    # Make sure you have a file named 'test_face.jpg' in the root folder!
    test_on_image("test_face.jpg")