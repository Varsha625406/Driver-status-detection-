import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import os
import urllib.request
import pygame
from sklearn.neural_network import MLPClassifier
from collections import deque

# EAR threshold below which eyes are considered closed
EAR_THRESHOLD = 0.25
# Number of consecutive frames eyes must be closed to trigger Critical alarm (approx 2s at 30fps)
CLOSED_EYES_FRAMES_THRESHOLD = 60

# MAR threshold above which mouth is considered open (yawning)
MAR_THRESHOLD = 0.5
# Number of consecutive frames mouth must be open to trigger a single yawn
YAWN_CONSECUTIVE_FRAMES = 15
# Time window to count yawning frequency (in seconds) - 1 minute
YAWN_TIME_WINDOW = 60

# Mediapipe face mesh landmarks for left and right eye
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
# Mediapipe inner lip landmarks for yawning detection
MOUTH_INDICES = [78, 308, 82, 87, 13, 14, 312, 317]

def download_model():
    model_path = 'face_landmarker.task'
    if not os.path.exists(model_path):
        print("Downloading MediaPipe Face Landmarker model...")
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
        print("Download complete.")
    return model_path

def download_alarm_sound():
    sound_path = 'alarm.ogg'
    if not os.path.exists(sound_path):
        print("Downloading alarm sound...")
        # A standard free alarm sound from Google's sound library
        url = "https://actions.google.com/sounds/v1/alarms/alarm_clock.ogg"
        urllib.request.urlretrieve(url, sound_path)
        print("Alarm sound downloaded.")
    return sound_path

def euclidean_distance(point1, point2):
    return np.linalg.norm(np.array(point1) - np.array(point2))

def get_ear(eye_points, landmarks, img_w, img_h):
    # Extract points
    coords = []
    for idx in eye_points:
        point = landmarks[idx]
        x = int(point.x * img_w)
        y = int(point.y * img_h)
        coords.append((x, y))
    
    # Calculate Euclidean distances between the vertical eye landmarks
    vertical_1 = euclidean_distance(coords[1], coords[5])
    vertical_2 = euclidean_distance(coords[2], coords[4])
    
    # Calculate Euclidean distance between the horizontal eye landmarks
    horizontal = euclidean_distance(coords[0], coords[3])
    
    # Calculate EAR
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear

def get_mar(landmarks, img_w, img_h):
    def pt(idx):
        p = landmarks[idx]
        return (int(p.x * img_w), int(p.y * img_h))
        
    p78 = pt(78)
    p308 = pt(308)
    p82 = pt(82)
    p87 = pt(87)
    p13 = pt(13)
    p14 = pt(14)
    p312 = pt(312)
    p317 = pt(317)
    
    v1 = euclidean_distance(p82, p87)
    v2 = euclidean_distance(p13, p14)
    v3 = euclidean_distance(p312, p317)
    h = euclidean_distance(p78, p308)
    
    if h == 0:
        return 0
    return (v1 + v2 + v3) / (2.0 * h)

def train_drowsiness_model():
    print("Training AI Drowsiness Model (Neural Network)...")
    # Features: [Mean EAR (5s), Mean MAR (5s), Yawn Count (1m)]
    # Classes: 0 (Alert), 1 (Minor Fatigue), 2 (Severe Fatigue/Haptic), 3 (Critical)
    
    # Generate synthetic training data to represent the states
    X_train = []
    y_train = []
    
    # Class 0: Alert (High EAR, Low MAR, 0 Yawns)
    for _ in range(200):
        X_train.append([np.random.uniform(0.28, 0.40), np.random.uniform(0.0, 0.1), 0])
        y_train.append(0)
        
    # Class 1: Minor Fatigue (Normal EAR, Normal MAR, 1 Yawn)
    for _ in range(150):
        X_train.append([np.random.uniform(0.25, 0.35), np.random.uniform(0.0, 0.2), 1])
        y_train.append(1)
        
    # Class 2: Severe Fatigue / Haptic (Lowering EAR, >1 Yawns)
    for _ in range(150):
        X_train.append([np.random.uniform(0.20, 0.28), np.random.uniform(0.2, 0.6), np.random.randint(2, 5)])
        y_train.append(2)
        
    # Class 3: Critical (EAR extremely low for sustained period)
    for _ in range(100):
        X_train.append([np.random.uniform(0.0, 0.18), np.random.uniform(0.0, 0.2), np.random.randint(0, 5)])
        y_train.append(3)
        
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    # Initialize and train a Multilayer Perceptron (Neural Network)
    clf = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    
    print("AI Model Training Complete!")
    return clf

def main():
    model_path = download_model()
    sound_path = download_alarm_sound()
    
    # Train the Machine Learning Model
    ai_drowsiness_model = train_drowsiness_model()

    # Initialize pygame mixer for audio
    pygame.mixer.init()
    alarm_sound = pygame.mixer.Sound(sound_path)

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    
    # To count the number of consecutive frames the eye is closed or mouth is yawning
    frame_counter = 0
    yawn_counter = 0
    is_yawning = False
    yawn_timestamps = []
    
    # Rolling history for ML features
    ear_history = deque(maxlen=150) # 5 seconds at 30fps
    mar_history = deque(maxlen=150) # 5 seconds at 30fps
    
    alarm_on = False

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            break

        # Convert to RGB image and create MP Image object
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        # Detect face landmarks natively using Tasks API
        detection_result = detector.detect(mp_image)

        img_h, img_w, _ = image.shape
        
        # Default AI features if no face
        mean_ear = 0.3
        mean_mar = 0.0
        yawn_count = 0

        if detection_result.face_landmarks:
            for face_landmarks in detection_result.face_landmarks:
                left_ear = get_ear(LEFT_EYE_INDICES, face_landmarks, img_w, img_h)
                right_ear = get_ear(RIGHT_EYE_INDICES, face_landmarks, img_w, img_h)

                # Average EAR and calculate MAR
                ear = (left_ear + right_ear) / 2.0
                ear_history.append(ear)
                mean_ear = sum(ear_history) / len(ear_history)

                mar = get_mar(face_landmarks, img_w, img_h)
                mar_history.append(mar)
                mean_mar = sum(mar_history) / len(mar_history)

                # Check individual statuses
                if ear < EAR_THRESHOLD:
                    frame_counter += 1
                else:
                    frame_counter = 0
                    
                if mar > MAR_THRESHOLD:
                    yawn_counter += 1
                    if yawn_counter >= YAWN_CONSECUTIVE_FRAMES:
                        is_yawning = True
                else:
                    if is_yawning: # Yawn finished
                        yawn_timestamps.append(time.time())
                        is_yawning = False
                    yawn_counter = 0

                # Filter out old yawns
                current_time = time.time()
                yawn_timestamps = [t for t in yawn_timestamps if current_time - t <= YAWN_TIME_WINDOW]
                yawn_count = len(yawn_timestamps)

                # Prepare features for AI Model Prediction
                features = np.array([[mean_ear, mean_mar, yawn_count]])
                
                # Overwrite ML prediction if eyes are strictly closed for 2s (critical safety failure)
                if frame_counter >= CLOSED_EYES_FRAMES_THRESHOLD:
                    predicted_class = 3
                else:
                    # AI Model Predicts Drowsiness State
                    predicted_class = ai_drowsiness_model.predict(features)[0]

                if predicted_class == 3:
                    drowsiness_level = "Critical"
                    drowsiness_message = "Red Alert: Continuous Alarm"
                    drowsiness_color = (0, 0, 255) # Red
                elif predicted_class == 2:
                    drowsiness_level = "Severe Fatigue"
                    drowsiness_message = "AI Haptic Alert: Seat vibration triggered"
                    drowsiness_color = (0, 0, 255) # Red
                elif predicted_class == 1:
                    drowsiness_level = "Minor Fatigue"
                    drowsiness_message = "Visual Warning: Fatigue detected, take a break"
                    drowsiness_color = (0, 255, 255) # Yellow
                else:
                    drowsiness_level = "Alert"
                    drowsiness_message = "Safe Driving"
                    drowsiness_color = (0, 255, 0) # Green

                # Highlight the eyes
                for idx in LEFT_EYE_INDICES + RIGHT_EYE_INDICES:
                    pt = face_landmarks[idx]
                    x = int(pt.x * img_w)
                    y = int(pt.y * img_h)
                    cv2.circle(image, (x, y), 2, (0, 255, 0), -1)

                # Highlight the mouth
                for idx in MOUTH_INDICES:
                    pt = face_landmarks[idx]
                    x = int(pt.x * img_w)
                    y = int(pt.y * img_h)
                    cv2.circle(image, (x, y), 2, (255, 0, 0), -1)

                cv2.putText(image, "EAR: {:.2f}".format(ear), (300, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(image, "MAR: {:.2f}".format(mar), (300, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(image, "State: {}".format(drowsiness_level), (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, drowsiness_color, 2)
                cv2.putText(image, "Msg: {}".format(drowsiness_message), (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, drowsiness_color, 2)
                            
                cv2.putText(image, "Mean EAR: {:.2f}".format(mean_ear), (300, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(image, "Yawns (1m): {}".format(yawn_count), (300, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

                if drowsiness_level == "Critical":
                    if not alarm_on:
                        alarm_on = True
                        print("CRITICAL DROWSINESS! ALARM TRIGERRED!")
                        alarm_sound.play(-1) # Play in an infinite loop
                    
                    cv2.putText(image, "WAKE UP!", (10, 400),
                                cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 0, 255), 4)
                elif drowsiness_level == "Severe Fatigue":
                    if alarm_on:
                        alarm_sound.stop()
                        alarm_on = False
                    
                    # Mock haptic alert visually triggered by AI
                    print("ML PREDICTION BZZZ! HAPTIC ALERT: SEAT VIBRATING!")
                    cv2.rectangle(image, (0, 0), (img_w, img_h), (0, 0, 255), 10)
                elif drowsiness_level == "Minor Fatigue":
                    if alarm_on:
                        alarm_sound.stop()
                        alarm_on = False
                    
                    # Visual warning for Yellow Alert
                    cv2.rectangle(image, (0, 0), (img_w, img_h), (0, 255, 255), 10)
                else:
                    if alarm_on:
                        alarm_sound.stop()
                        alarm_on = False

        cv2.imshow('Driver Drowsiness Detection', image)

        # Exit on pressing 'q'
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()

if __name__ == "__main__":
    main()
  