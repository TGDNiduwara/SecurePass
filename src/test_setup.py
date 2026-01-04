import tensorflow as tf
import cv2
import mtcnn
import numpy as np

def check_gpu():
    print("TensorFlow Version:", tf.__version__)
    print("OpenCV Version:", cv2.__version__)
    print("MTCNN installed successfully.")
    
    # Simple formatting error for Ruff to catch (extra spaces)
    x =  1 
    print(f"Setup Complete. Random number: {np.random.rand()}")

if __name__ == "__main__":
    check_gpu()