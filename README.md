# 🚗 Real-Time Driver Drowsiness Detection System with AI

A hybrid computer vision and machine learning application that detects driver fatigue in real-time. It monitors eye closures and yawning frequency, classifying the driver's state using a Neural Network and triggering alerts when sleepiness is detected.

## ✨ Features

*   **Facial Landmark Tracking:** Powered by **Google MediaPipe Face Landmarker** to track 478 3D facial landmarks in real-time.
*   **Eye Aspect Ratio (EAR):** Measures eye openings to detect blinking and prolonged eye closure.
*   **Mouth Aspect Ratio (MAR):** Analyzes lip coordinates to count yawning frequency within a 60-second rolling window.
*   **Machine Learning Brain:** Uses a custom-trained **Multi-Layer Perceptron (MLP) Neural Network** from `scikit-learn` to classify fatigue into 4 stages:
    1.  🟢 **Alert** - Safe driving.
    2.  🟡 **Minor Fatigue** - Visual warnings to take a break.
    3.  🔴 **Severe Fatigue** - Triggers a simulated haptic seat vibration.
    4.  🚨 **Critical** - Triggers a continuous, loud audio alarm.
*   **Safety Override Failsafe:** Instantly triggers the critical alarm if eyes remain closed for 2 seconds (~60 frames), bypassing the ML prediction for maximum safety.

## 🛠️ Requirements & Installation

Make sure you have Python 3.8+ installed. Install the dependencies using:

```bash
pip install -r requirements.txt
```

## 🚀 Running the Application

To start the system, execute:

```bash
python main.py
```

### Controls
*   Press **`q`** on your keyboard while focusing on the video window to safely exit and turn off the webcam feed.

## 🧠 How it Works

1.  **Frame Capture:** OpenCV reads frames from the webcam in real-time.
2.  **Landmark Extraction:** MediaPipe isolates eye and mouth coordinates.
3.  **Feature Computation:** The system computes the average EAR and MAR over a rolling 5-second window, along with the yawn count over the last 60 seconds.
4.  **AI Classification:** These 3 inputs are fed into the MLP Classifier to predict the driver's cognitive fatigue state.
5.  **Alert Dispatch:** Depending on the predicted class, Pygame plays an alarm or OpenCV renders visual warning indicators.
