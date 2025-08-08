import os
import cv2
import time
import numpy as np
import face_recognition
import pyttsx3
import firebase_admin
from firebase_admin import credentials, db
from datetime import datetime
import mediapipe as mp
import speech_recognition as sr

# --------------------- INITIAL SETUP ---------------------
try:
    cred = credentials.Certificate("serviceAccountKey.json")
    firebase_admin.initialize_app(cred, {
        'databaseURL': 'https://test-app-d2e4b-default-rtdb.asia-southeast1.firebasedatabase.app/'
    })
    firebase_available = True
    print("Firebase initialized successfully")
except Exception as e:
    print(f"Firebase initialization failed: {e}")
    firebase_available = False

# Initialize speech recognition
recognizer = sr.Recognizer()
engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

# Liveliness detection configuration
LIVELINESS_ENABLED = True
FACE_THRESHOLD = 0.9
EYE_AR_THRESHOLD = 0.25
MOUTH_AR_THRESHOLD = 0.8
BLINK_COUNTER_THRESHOLD = 3

# MediaPipe face mesh for liveliness detection
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(static_image_mode=False, max_num_hands=1)

# --------------------- SPEECH FUNCTIONS ---------------------
def speak(text):
    """Text-to-speech function"""
    engine.say(text)
    engine.runAndWait()

def listen():
    """Speech recognition function with timeout handling"""
    try:
        with sr.Microphone() as source:
            speak("Please tell me your name")
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=1)
            try:
                audio = recognizer.listen(source, timeout=3, phrase_time_limit=3)
                name = recognizer.recognize_google(audio)
                return name
            except sr.WaitTimeoutError:
                # Timeout while waiting for speech
                return None
            except sr.UnknownValueError:
                # Could not understand audio
                return None
            except sr.RequestError:
                # Could not request results
                return None
    except Exception as e:
        print(f"Microphone error: {e}")
        return None

# --------------------- LIVELINESS DETECTION ---------------------
class LivelinessDetector:
    def __init__(self):
        self.previous_landmarks = None
        self.frame_count = 0
        self.stable_frames = 0
        self.movement_history = []
        self.texture_threshold = 100
        
    def detect_liveliness(self, frame):
        """
        Enhanced liveliness detection with multiple checks
        Returns: (is_live, processed_frame)
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        is_live = False
        processed_frame = frame.copy()
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            h, w = frame.shape[:2]
            
            # Get multiple facial landmarks for better detection
            landmarks = []
            key_points = [1, 152, 33, 263, 61, 291]  # nose, chin, eyes, mouth
            
            for idx in key_points:
                landmark = face_landmarks.landmark[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                landmarks.append([x, y])
            
            landmarks = np.array(landmarks)
            
            # 1. Movement detection
            movement_score = 0
            if self.previous_landmarks is not None:
                distances = np.linalg.norm(landmarks - self.previous_landmarks, axis=1)
                movement_score = np.mean(distances)
                
                # Real person has micro-movements
                if movement_score > 0.3:  # More sensitive threshold
                    self.movement_history.append(movement_score)
                    if len(self.movement_history) > 5:
                        self.movement_history.pop(0)
                        
                    # Check for natural movement pattern
                    if len(self.movement_history) >= 3:
                        movement_variance = np.var(self.movement_history)
                        if movement_variance > 0.01:  # Natural movement has variance
                            self.stable_frames += 1
                        else:
                            self.stable_frames = max(0, self.stable_frames - 2)
                else:
                    self.stable_frames = max(0, self.stable_frames - 1)
            
            self.previous_landmarks = landmarks
            
            # 2. Texture analysis for photo detection
            # Extract face region
            face_region = self._get_face_region(frame, face_landmarks, h, w)
            if face_region is not None:
                # Check for high-frequency texture (real skin vs printed photo)
                gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
                laplacian = cv2.Laplacian(gray_face, cv2.CV_64F)
                texture_variance = laplacian.var()
                
                # Real skin has more texture variance
                is_texture_real = texture_variance > 50
                
                # 3. Edge detection for photo edges
                edges = cv2.Canny(gray_face, 50, 150)
                edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
                
                # Photos have different edge patterns
                is_edge_real = edge_density < 0.3
                
                # Combine all checks
                is_movement_real = self.stable_frames >= 4
                is_live = is_movement_real and is_texture_real and is_edge_real
            
            # Draw detection points
            for i, (x, y) in enumerate(landmarks):
                color = (0, 255, 0) if is_live else (0, 0, 255)
                cv2.circle(processed_frame, (x, y), 2, color, -1)
            
            # Display detailed status
            status_color = (0, 255, 0) if is_live else (0, 0, 255)
            status_text = "REAL PERSON" if is_live else "PHOTO DETECTED"
            cv2.putText(processed_frame, f"Liveliness: {status_text}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            if len(self.movement_history) > 0:
                movement_info = f"Movement: {self.stable_frames}/4"
                texture_info = f"Texture: {'Real' if is_texture_real else 'Flat'}"
                cv2.putText(processed_frame, movement_info, (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
                cv2.putText(processed_frame, texture_info, (10, 80), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
        
        return is_live, processed_frame
    
    def _get_face_region(self, frame, face_landmarks, h, w):
        """Extract face region for texture analysis"""
        try:
            # Get face bounding box
            x_coords = [int(lm.x * w) for lm in face_landmarks.landmark]
            y_coords = [int(lm.y * h) for lm in face_landmarks.landmark]
            
            x_min, x_max = max(0, min(x_coords)), min(w, max(x_coords))
            y_min, y_max = max(0, min(y_coords)), min(h, max(y_coords))
            
            if x_max > x_min and y_max > y_min:
                face_region = frame[y_min:y_max, x_min:x_max]
                if face_region.size > 0:
                    return cv2.resize(face_region, (100, 100))
        except:
            pass
        return None

# Initialize liveliness detector
liveliness_detector = LivelinessDetector()

# --------------------- LOAD KNOWN FACES ---------------------
known_faces = []
known_names = []
image_folder = "images"

print("Loading known faces...")
for file in os.listdir(image_folder):
    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        image_path = os.path.join(image_folder, file)
        try:
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                known_faces.append(encodings[0])
                known_names.append(os.path.splitext(file)[0])
                print(f"Loaded: {file}")
            else:
                print(f"No face found in: {file}")
        except Exception as e:
            print(f"Error loading {file}: {e}")

print(f"Loaded {len(known_faces)} known faces")

# --------------------- ATTENDANCE LOGGING ---------------------
def mark_attendance(name, frame, wave=False, is_live=False):
    """Enhanced attendance logging with liveliness verification"""
    
    if not is_live and LIVELINESS_ENABLED:
        speak("Please ensure you are a real person. Look at the camera and blink naturally.")
        return
    
    if name == "Visitor":
        # Handle visitor registration
        speak("Hello visitor, please tell me your name")
        name = listen()
        if not name:
            name = input("Enter Visitor Name: ")

        speak(f"Welcome {name}, to the office.")
        
    photo_path = f"visitors/visitor_photos/{name}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
    os.makedirs(os.path.dirname(photo_path), exist_ok=True)
    cv2.imwrite(photo_path, frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)
    return name
        
    if not firebase_available:
        print(f"Firebase not available - would mark attendance for: {name}")
        speak(f"Hello {name}, check-in recorded.")
        engine.runAndWait()
        return
        
    try:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        user_ref = db.reference(f"attendance/{name}")
        records = user_ref.get()

        if not records:
            user_ref.push({"check_in": now, "check_out": None})
            speak(f"Hello {name}, check-in recorded.")
        else:
            last_key = sorted(records.keys())[-1]
            last_record = records[last_key]
            if last_record.get("check_out"):
                user_ref.push({"check_in": now, "check_out": None})
                speak(f"Hello again {name}, check-in recorded.")
            elif wave:
                user_ref.child(last_key).update({"check_out": now})
                speak(f"Goodbye {name}, check-out recorded with wave.")
            else:
                speak(f"{name}, please wave to check out.")
        engine.runAndWait()
    except Exception as e:
        print(f"Error marking attendance: {e}")
        speak("Error recording attendance")
        engine.runAndWait()

# --------------------- HAND WAVE DETECTION ---------------------
def detect_hand_wave(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands_detector.process(rgb)
    return bool(result.multi_hand_landmarks)

# --------------------- MAIN LOOP ---------------------
def main():
    video_capture = cv2.VideoCapture(0)
    
    if not video_capture.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Camera opened successfully")
    
    FRAME_SKIP = 5
    RUN_DURATION = 60
    start_time = time.time()
    frame_counter = 0

    print("Starting face recognition with liveliness detection...")
    print("Press 'e' to exit")
    print("Wave your hand to check out")
    print("Visitors will be prompted to register")
    print("Liveliness detection: {}".format("Enabled" if LIVELINESS_ENABLED else "Disabled"))

    # Track detected people and liveliness state
    detected_people = set()
    liveliness_verified = {}
    
    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Error: Could not read frame from camera")
            break

        # Resize frame for processing
        resized_frame = cv2.resize(frame, (640, 480))
        
        # Perform liveliness detection
        is_live, processed_frame = liveliness_detector.detect_liveliness(resized_frame)
        
        # Proceed with face recognition
        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for encoding, location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_faces, encoding, tolerance=0.6)
            name = "Visitor"
            
            if True in matches:
                name = known_names[matches.index(True)]

            top, right, bottom, left = location
            color = (0, 255, 0) if is_live else (0, 255, 255)
            cv2.rectangle(processed_frame, (left, top), (right, bottom), color, 2)
            cv2.putText(processed_frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

            # Track liveliness verification per person
            if name not in liveliness_verified:
                liveliness_verified[name] = False
            
            if is_live and not liveliness_verified[name]:
                liveliness_verified[name] = True
                mark_attendance(name, frame, is_live=True)

            if name == "Visitor":
                status = "Live" if is_live else "Verifying..."
                cv2.putText(processed_frame, f"Visitor - {status}", (left, bottom + 20), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            else:
                status = "Live" if is_live else "Verifying..."
                cv2.putText(processed_frame, f"Known - {status}", (left, bottom + 20), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Display system status
        status_y = 30
        liveliness_status = "Active" if is_live else "Verifying Liveliness"
        status_color = (0, 255, 0) if is_live else (0, 255, 255)
        cv2.putText(processed_frame, f"Liveliness: {liveliness_status}", (10, status_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        cv2.imshow("Face Attendance System with Liveliness Detection", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("e"):
            break
        if time.time() - start_time > RUN_DURATION:
            print("Time limit reached")
            break

    video_capture.release()
    cv2.destroyAllWindows()
    print("Application closed")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Application interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cv2.destroyAllWindows()

