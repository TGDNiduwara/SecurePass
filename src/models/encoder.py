import numpy as np
from keras_facenet import FaceNet

class FaceEncoder:
    def __init__(self):
        """
        Initialize the FaceNet model.
        This will download the weights the first time it runs.
        """
        print("Loading FaceNet model...")
        self.model = FaceNet()
        print("FaceNet model loaded successfully.")

    def get_embedding(self, face_pixels):
        """
        Takes a face image (numpy array) and returns a 128-dimensional embedding.
        
        Args:
            face_pixels: A numpy array of shape (height, width, 3). 
                         The model expects 160x160, but keras-facenet handles resizing internally usually.
                         However, for best accuracy, we should feed it 160x160.
        
        Returns:
            embedding: A numpy array of shape (128,)
        """
        # Ensure input is an array
        face_pixels = np.array(face_pixels)
        
        # If the image is (160, 160, 3), we need to make it (1, 160, 160, 3) for the batch
        # The library's `embeddings` method handles the batching and preprocessing (standardization).
        if face_pixels.ndim == 3:
            face_pixels = np.expand_dims(face_pixels, axis=0)
            
        # Generate embedding
        # detections is a list of embeddings. We only sent one image, so we take the first result.
        embeddings = self.model.embeddings(face_pixels)
        
        return embeddings[0]

# Simple check to run if this file is executed directly
if __name__ == "__main__":
    encoder = FaceEncoder()
    # Create a dummy black image (160x160 pixels, 3 channels)
    dummy_face = np.zeros((160, 160, 3))
    vector = encoder.get_embedding(dummy_face)
    
    print(f"\nOutput Vector Shape: {vector.shape}")
    print(f"First 5 values: {vector[:5]}")
    print("Stage 2 Complete: Model is generating embeddings!")