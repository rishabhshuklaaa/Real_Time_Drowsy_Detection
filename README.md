# Real-Time Drowsiness Detection System

 ## 📖 About The Project

This project is an end-to-end solution designed to prevent accidents caused by driver fatigue. It monitors the driver's eyes using a webcam or a pre-recorded video file. The system uses a Convolutional Neural Network (CNN), built with TensorFlow and a transfer learning approach on the MobileNet architecture, to classify eye states as "Awake" or "Sleepy".

When drowsy behavior (eyes closed for a set duration) is detected, an audible alarm is triggered, and the event is logged with a timestamp in a local SQLite database for future review.

---
## ✨ Features

* **Live Detection:** Real-time drowsiness monitoring using a webcam.
* **Audio Alerts:** Triggers a looping alarm sound when drowsiness is detected consistently.
* **Event Logging:** Saves all triggered alerts with timestamps to a SQLite database.
* **Web-Based UI:** A simple and interactive user interface built with Streamlit.

---
## 🛠️ Tech Stack

* **Machine Learning:** Python, TensorFlow, Keras, OpenCV
* **Web Framework:** Streamlit
* **Database:** SQLite
* **Data Handling:** Pandas, NumPy
* **Audio:** Pygame

---
## ⚙️ Getting Started

Follow these steps to get the project running on your local machine.

### Prerequisites

You need to have Python installed on your system. This project was built with Python 3.11.

### Installation

1.  **Clone the repository:**
    ```sh
    git clone [https://github.com/rishabhshuklaaa/Real_Time_Drowsy_Detection.git](https://github.com/rishabhshuklaaa/Real_Time_Drowsy_Detection.git)
    cd Real_Time_Drowsy_Detection
    ```
    *Note: Cloning the repository includes the necessary Haar Cascade (`.xml`) files and the pre-trained Keras model (`.keras`).*

2.  **Create and activate a virtual environment (recommended):**
    ```sh
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate

    # For macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required packages:**
    ```sh
    pip install -r requirements.txt
    ```

---
## 🚀 Usage

1.  Ensure you have a webcam connected (for live detection mode).
2.  Run the Streamlit application from your terminal:
    ```sh
    streamlit run app.py
    ```
3.  Your web browser will open with the application running. Choose a mode from the sidebar to begin.

---
