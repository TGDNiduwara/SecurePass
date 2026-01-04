import streamlit as st
import cv2
import numpy as np
import os
import sys

# --- PATH FIX ---
# Get the absolute path of the current file (dashboard.py)
current_dir = os.path.dirname(os.path.abspath(__file__))
# Go up two levels to reach the project root (SecurePass/)
root_dir = os.path.join(current_dir, "..", "..")
# Add it to Python's "search path"
sys.path.append(root_dir)
# ----------------

# Set env var to silence Keras logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from src.db.identity_manager import IdentityManager
from src.processing.detector import FaceDetector

# Page Config
st.set_page_config(page_title="SecurePass Gate", page_icon="🔒")

# Load Resources (Cached so they don't reload on every click)
@st.cache_resource
def load_system():
    return IdentityManager(), FaceDetector()

manager, detector = load_system()

# --- SIDEBAR: ADMIN PANEL ---
st.sidebar.title("👮 Admin Panel")
st.sidebar.write("### Database Stats")
st.sidebar.write(f"Users Registered: {len(manager.known_faces)}")
st.sidebar.write(list(manager.known_faces.keys()))

# Registration Section
st.sidebar.markdown("---")
st.sidebar.write("### 🆕 Add New User")
new_name = st.sidebar.text_input("Name")
reg_file = st.sidebar.file_uploader("Upload Photo", type=['jpg', 'png'])

if st.sidebar.button("Register User"):
    if new_name and reg_file:
        # Save uploaded file temporarily
        bytes_data = reg_file.getvalue()
        cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        
        # Save to disk for the manager to read (simplest way given our existing code)
        temp_path = "temp_register.jpg"
        cv2.imwrite(temp_path, cv2_img)
        
        success = manager.register_user(new_name, temp_path)
        if success:
            st.sidebar.success(f"Registered {new_name}!")
            # Reload the page to update the list
            st.rerun() 
        else:
            st.sidebar.error("Face not detected. Try another photo.")
    else:
        st.sidebar.warning("Please provide name and photo.")


# --- MAIN PAGE: THE GATE ---
st.title("🔒 SecurePass: Biometric Entry")

st.write("Please look at the camera and click **'Take Photo'** to scan.")

# This widget uses the BROWSER'S access to the webcam (Works on Windows!)
camera_image = st.camera_input("Scanner")

if camera_image:
    # 1. Convert the input to OpenCV format
    bytes_data = camera_image.getvalue()
    cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

    # 2. Detect Face
    face_crop, box = detector.extract_face(cv2_img)

    if face_crop is not None:
        # 3. Get Embedding
        current_embedding = manager.encoder.get_embedding(face_crop)

        # 4. Compare (Logic copied from SecureGate)
        best_dist = float('inf')
        best_name = "Unknown"
        
        for name, db_embedding in manager.known_faces.items():
            db_embedding = np.array(db_embedding)
            dist = np.linalg.norm(current_embedding - db_embedding)
            if dist < best_dist:
                best_dist = dist
                best_name = name

        # 5. Display Result
        # Draw box on image
        x, y, w, h = box
        
        THRESHOLD = 0.9 # Same threshold as before
        
        if best_dist < THRESHOLD:
            # UNLOCK
            st.success(f"✅ ACCESS GRANTED: **{best_name}**")
            st.metric("Confidence Score", f"{best_dist:.4f}", delta="Low Distance is Good")
            cv2.rectangle(cv2_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
        else:
            # DENIED
            st.error(f"⛔ ACCESS DENIED: **Unknown Person**")
            st.metric("Distance Score", f"{best_dist:.4f}", delta_color="inverse", delta="Too High (> 0.9)")
            cv2.rectangle(cv2_img, (x, y), (x+w, y+h), (0, 0, 255), 3)

        # Show the processed image
        # Convert BGR (OpenCV) back to RGB (Streamlit)
        img_rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
        st.image(img_rgb, caption="Processed Feed")

    else:
        st.warning("⚠️ No face detected. Please step closer.")