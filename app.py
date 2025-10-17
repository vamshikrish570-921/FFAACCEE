import streamlit as st
from deepface import DeepFace
import cv2
import numpy as np

st.set_page_config(page_title="Facial Expression Recognition", layout="wide")
st.title("😊 Online Facial Expression Recognition (Webcam Compatible)")

st.write("Take a photo with your webcam and I’ll detect your facial expression!")

# Use Streamlit's built-in webcam capture
img_file = st.camera_input("Capture your face")

if img_file is not None:
    # Convert image to a format DeepFace can read
    bytes_data = img_file.getvalue()
    np_img = np.frombuffer(bytes_data, np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    # Analyze emotion
    with st.spinner("Analyzing your facial expression..."):
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        dominant_emotion = result[0]['dominant_emotion']

    # Display result
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=f"Detected Emotion: {dominant_emotion}")
    st.success(f"Your facial expression looks **{dominant_emotion.upper()}** 😄")
