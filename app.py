import streamlit as st
import cv2
import numpy as np
from keras.models import load_model
import pygame
import time
import sqlite3
from datetime import datetime
import pandas as pd
import os

# --- Application Setup and Configuration ---
st.set_page_config(page_title="Drowsiness Detection", layout="wide")
st.title("Real-Time Drowsiness Detection System")

# --- Load Resources (Cached for Performance) ---
@st.cache_resource
def load_resources():
    """Loads the model, cascades, and alarm sound only once."""
    try:
        # Correctly join the folder and file name into a single path
        model_path = os.path.join('model', 'drowsy_eye_detect_best.keras')
        face_cascade_path = os.path.join('haarcascades', 'haarcascade_frontalface_default.xml')
        eye_cascade_path = os.path.join('haarcascades', 'haarcascade_eye_tree_eyeglasses.xml')

        # Load resources using the correct single path variables
        model = load_model(model_path)
        face_cascade = cv2.CascadeClassifier(face_cascade_path)
        eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

        # Check if the cascade files loaded correctly
        if face_cascade.empty():
            st.error(f"Failed to load face cascade from path: {face_cascade_path}")
        if eye_cascade.empty():
            st.error(f"Failed to load eye cascade from path: {eye_cascade_path}")

    except Exception as e:
        st.error(f"An error occurred while loading ML resources: {e}")
        return None, None, None, None

    # Load alarm sound
    pygame.mixer.init()
    try:
        alarm_sound = pygame.mixer.Sound("alarm.wav")
    except pygame.error:
        st.error("Alarm sound file 'alarm.wav' not found. Alarm will not be available.")
        alarm_sound = None
        
    return model, face_cascade, eye_cascade, alarm_sound

    

model, face_cascade, eye_cascade, alarm_sound = load_resources()

# --- Database Functions ---
def init_db():
    """Initializes the database and log table."""
    with sqlite3.connect('drowsiness_log.db') as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                event TEXT NOT NULL
            )
        ''')

def add_log(event_type):
    """Adds a new event to the database."""
    with sqlite3.connect('drowsiness_log.db') as conn:
        conn.execute("INSERT INTO logs (timestamp, event) VALUES (?, ?)", (datetime.now(), event_type))

init_db()

# --- Core Detection Logic ---
def process_and_predict(frame, state):
    """
    Processes a frame to detect drowsiness, updates the state, and returns the annotated frame.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    is_awake = False # Default to not awake

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 6)

        if len(eyes) > 0:
            (ex, ey, ew, eh) = eyes[0]
            eye_roi = roi_color[ey:ey+eh, ex:ex+ew]
            
            final_image_rgb = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2RGB)
            final_image = cv2.resize(final_image_rgb, (224, 224))
            final_image = np.expand_dims(final_image, axis=0) / 255.0
            
            prediction = model.predict(final_image, verbose=0)
            
            # **CORRECTED LOGIC**: If score is low (< 0.5), it means "Awake" (class 0).
            if prediction[0][0] < 0.5:
                is_awake = True
    
    # Update state based on current frame's prediction
    if is_awake:
        state['closed_counter'] = 0
        state['status'] = "Awake"
        if state['alarm_on']:
            alarm_sound.stop()
            state['alarm_on'] = False
    else:
        state['closed_counter'] += 1
        state['status'] = "Eyes Closed"
        if state['closed_counter'] >= state['threshold']:
            state['status'] = "DROWSINESS ALERT!"
            if not state['alarm_on'] and alarm_sound:
                alarm_sound.play(-1) # Play in a loop
                state['alarm_on'] = True
                add_log("Drowsiness Alert Triggered")
                
    return frame, state

# --- Streamlit UI ---

# Sidebar for options
st.sidebar.title("Options")
app_mode = st.sidebar.selectbox("Choose the App Mode", ["About / Event Log", "Live Detection", "Upload Video"])

if app_mode == "About / Event Log":
    st.markdown("### This is a real-time drowsiness detection application.")
    st.markdown("Navigate to **Live Detection** for webcam monitoring or **Upload Video** to process a pre-recorded file.")

    st.subheader("Drowsiness Event Log")
    if st.button("Refresh Log"):
        pass # Reruns the script, automatically refreshing the log

    try:
        conn = sqlite3.connect('drowsiness_log.db')
        logs_df = pd.read_sql_query("SELECT * FROM logs ORDER BY timestamp DESC", conn)
        st.dataframe(logs_df)
        conn.close()
    except Exception as e:
        st.write("No logs to display yet.")

elif app_mode == "Live Detection":
    st.header("Live Webcam Drowsiness Detection")
    
    # Use st.session_state to preserve state across reruns
    if 'run_webcam' not in st.session_state:
        st.session_state['run_webcam'] = False
        st.session_state['closed_counter'] = 0
        st.session_state['alarm_on'] = False
        st.session_state['status'] = ""
        st.session_state['threshold'] = 45 # Approx. 3 seconds at ~15 FPS

    run = st.checkbox('Start Webcam', key='run_webcam')
    st_frame = st.empty()
    
    if run:
        cap = cv2.VideoCapture(0)
        while cap.isOpened() and st.session_state['run_webcam']:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame, state = process_and_predict(frame, st.session_state)
            
            color = (0, 255, 0) if state['status'] == "Awake" else (0, 0, 255)
            cv2.putText(frame, f"Status: {state['status']}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
            
            st_frame.image(frame, channels="BGR", use_column_width=True)
        
        cap.release()
    else:
        # Stop alarm and reset state when checkbox is unchecked
        if st.session_state.get('alarm_on', False):
             alarm_sound.stop()
             st.session_state['alarm_on'] = False
        st.write("Webcam stopped.")

elif app_mode == "Upload Video":
    st.header("Process a Video File")
    uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])

    if uploaded_file is not None:
        if not os.path.exists("uploads"):
            os.makedirs("uploads")
        file_path = os.path.join("uploads", uploaded_file.name)
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.success(f"Video '{uploaded_file.name}' uploaded successfully.")

        if st.button("Process Video"):
            # State for video processing (resets each time)
            state = {'closed_counter': 0, 'alarm_on': False, 'status': "", 'threshold': 45}

            cap = cv2.VideoCapture(file_path)
            st_frame = st.empty()

            with st.spinner('Processing video...'):
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame, state = process_and_predict(frame, state)
                    
                    color = (0, 255, 0) if state['status'] == "Awake" else (0, 0, 255)
                    cv2.putText(frame, f"Status: {state['status']}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
                    
                    st_frame.image(frame, channels="BGR", use_column_width=True)

            cap.release()
            if state['alarm_on']: # Stop alarm if it was playing at the end
                alarm_sound.stop()
            st.success("Video processing complete.")


# streamlit run app.py