"""
Driver Drowsiness Detection System
----------------------------------
This beginner-friendly Python script uses the webcam to monitor the driver's eyes.
If the eyes remain closed for 2-3 seconds, an alarm will sound.

Required Packages:
    pip install opencv-python mediapipe numpy
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import winsound  # Built-in Windows library for playing sounds
import threading

# -------------------------------------------------------------------
# 1. Initialization and Configuration
# -------------------------------------------------------------------

# Threshold for Eye Aspect Ratio (EAR). Below this value, eyes are considered closed.
# You may need to tweak this slightly depending on the lighting and the person's eyes.
EAR_THRESHOLD = 0.22  # Lowered from 0.25 for better accuracy (less false positives)

# How many seconds the eyes must be closed to trigger the alarm
DROWSINESS_TIME_THRESHOLD = 2.0  

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,             # We only need to track the driver
    refine_landmarks=True,       # More accurate landmarks around the eyes
    min_detection_confidence=0.3, # Lowered to 0.3 to detect faces further away
    min_tracking_confidence=0.3   # Lowered to 0.3 to track faces further away
)

# Landmark indices for the left and right eyes based on MediaPipe Face Mesh
# These points map to the outline of the eye.
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# -------------------------------------------------------------------
# 2. Helper Functions
# -------------------------------------------------------------------

def play_alarm():
    """Play a continuous sequence of beeps for about 3 seconds."""
    print("[ALARM] Starting beep sequence (may play on default audio output).")
    for i in range(6):  # 6 beeps of 250ms each = 3 seconds total
        winsound.Beep(1500, 250)
        time.sleep(0.10)  # Short pause between beeps
    print("[ALARM] Beep sequence complete.")

def calculate_ear(eye_landmarks):
    """
    Calculates the Eye Aspect Ratio (EAR) given 6 landmarks of an eye.
    The EAR helps determine how "open" or "closed" an eye is.
    """
    # Vertical distances between the top and bottom eye landmarks
    v1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    v2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    
    # Horizontal distance between the left and right eye landmarks
    h = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    
    # Guard against division by zero (which can happen if landmarks coincide)
    if h == 0:
        return 0.0
    # EAR Formula: (v1 + v2) / (2 * h)
    ear = (v1 + v2) / (2.0 * h)
    return ear

# -------------------------------------------------------------------
# 3. Main Video Loop
# -------------------------------------------------------------------

def main():
    # Open the default webcam (0 is usually the built-in webcam)
    cap = cv2.VideoCapture(0)
    
    # Set desired capture resolution (width x height).
    # You can adjust these values; some cameras may not support all resolutions.
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        print("Please ensure your webcam is connected and not being used by another app.")
        return

    # Tracking variable to record when the eyes were first closed
    eyes_closed_start_time = None
    
    # Tracking variable to force the status to show on screen while alarm is active
    alarm_playing_until = 0

    print("Starting Drowsiness Detection... Press 'Q' to quit.")
    
    # Create the window structure and set a moderate size (not full screen)
    cv2.namedWindow("Driver Drowsiness Detection", cv2.WINDOW_NORMAL)
    # desired display size (width x height) in pixels
    DISPLAY_WIDTH = 800
    DISPLAY_HEIGHT = 600
    cv2.resizeWindow("Driver Drowsiness Detection", DISPLAY_WIDTH, DISPLAY_HEIGHT)
    # don't force full screen so the window stays medium-sized

    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from webcam.")
            break

        # Flip the frame horizontally for a selfie-view display
        frame = cv2.flip(frame, 1)
        
        # Convert the BGR image to RGB (MediaPipe requires RGB color format)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the RGB frame to find face landmarks
        results = face_mesh.process(rgb_frame)
        
        # Get frame dimensions (height, width)
        h, w, _ = frame.shape
        # Optionally update our stored width/height if it changed due to camera settings
        FRAME_WIDTH, FRAME_HEIGHT = w, h
        
        # Default status message and color
        # Also, guarantee the text renders no matter what state the eyes are in right now
        if time.time() < alarm_playing_until:
            status = "DROWSINESS DETECTED"
            color = (0, 0, 255) # Red 
        else:
            status = "Driver Awake"
            color = (0, 255, 0) # Green
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                
                # Draw the full face mesh outline/tesselation for a cool visual effect
                # This fulfills the "draw landmarks around the face" requirement
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )

                # Extract (x, y) coordinates for the left eye
                left_eye_points = np.array([
                    [int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] 
                    for i in LEFT_EYE
                ], dtype=np.float64)
                
                # Extract (x, y) coordinates for the right eye
                right_eye_points = np.array([
                    [int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] 
                    for i in RIGHT_EYE
                ], dtype=np.float64)

                # Calculate Eye Aspect Ratio (EAR) for both eyes
                left_ear = calculate_ear(left_eye_points)
                right_ear = calculate_ear(right_eye_points)
                
                # Average EAR of both eyes
                avg_ear = (left_ear + right_ear) / 2.0
                
                # IMPORTANT: Print EAR to the terminal / debugger console so the user can calibrate
                print(f"Current EAR: {avg_ear:.3f} | Status: {'CLOSED' if avg_ear < EAR_THRESHOLD else 'OPEN'}")
                
                # Draw bright yellow lines specifically around the eyes
                # Thickness scaled based on screen size so it is visible from a distance
                cv2.polylines(frame, [np.int32(left_eye_points)], isClosed=True, color=(0, 255, 255), thickness=3)
                cv2.polylines(frame, [np.int32(right_eye_points)], isClosed=True, color=(0, 255, 255), thickness=3)

                # -------------------------------------------------------
                # 4. Drowsiness Logic
                # -------------------------------------------------------
                
                # Check if eyes are closed based on our EAR threshold
                if avg_ear < EAR_THRESHOLD:
                    # The eyes are closed
                    if eyes_closed_start_time is None:
                        # Record the exact time when eyes just closed
                        eyes_closed_start_time = time.time()
                    else:
                        # Calculate how long the eyes have been closed
                        time_closed = time.time() - eyes_closed_start_time
                        
                            # If eyes closed longer than our allowed threshold (2 seconds)
                        if time_closed >= DROWSINESS_TIME_THRESHOLD:
                            # Force the screen to show the warning for at least 3 seconds
                            alarm_playing_until = time.time() + 3.0
                            
                            status = "DROWSINESS DETECTED"
                            color = (0, 0, 255) # Red (Format: Blue, Green, Red)
                            
                            # Play an alarm sound using our custom pulsing sequence
                            # We use a background thread so the 3-second sequence doesn't freeze the video feed
                            if not any(t.name == 'AlarmThread' for t in threading.enumerate()):
                                # Redundantly force the status to update IMMEDIATELY before spinning the thread
                                status = "DROWSINESS DETECTED"
                                color = (0, 0, 255)
                                threading.Thread(target=play_alarm, name='AlarmThread', daemon=True).start()
                else:
                    # The eyes are open, reset the timer
                    eyes_closed_start_time = None

                # Optional: Display the EAR value on the screen to help debug the threshold
                cv2.putText(frame, f"EAR: {avg_ear:.2f}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
        # Draw the status text on the frame
        # Position slightly lower, text size bigger to be extremely visible
        cv2.putText(frame, status, (20, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)

        # Show the video feed in full screen mode (as configured above)
        cv2.imshow("Driver Drowsiness Detection", frame)

        # Wait for 1 ms and check if the user pressed the 'q' key to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting program...")
            break

    # -------------------------------------------------------------------
    # 5. Cleanup Resources
    # -------------------------------------------------------------------
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Wrap the main loop in a try/except so any unexpected error is reported
    try:
        main()
    except Exception as e:
        import traceback
        print("An exception occurred:")
        traceback.print_exc()
        # keep window open briefly so user sees error when not running in debugger
        time.sleep(2)
