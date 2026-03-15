# Driver Drowsiness Detection System 🚗💤

This is a beginner-friendly Python project that uses your webcam to detect if a driver is falling asleep. It monitors your eyes in real-time, calculates the Eye Aspect Ratio (EAR), and sounds an alarm if your eyes are closed for more than 2 seconds!

## Requirements 📦

Make sure you have Python 3.11 or higher installed on your system.

You will need the following Python libraries:
* `opencv-python`: For accessing your webcam and displaying the video feed.
* `mediapipe`: Google's framework for real-time face tracking and landmark detection.
* `numpy`: For fast math calculations (like finding the distance between eye points).

### How to Install in VS Code:
1. Open this folder in **VS Code**.
2. Open a new Terminal in VS Code by going to `Terminal > New Terminal` in the top menu.
3. Run the following command to install everything you need:
   ```bash
   pip install opencv-python mediapipe numpy
   ```

## How to Run it! 🚀

1. In VS Code, open the `drowsiness_detector.py` file.
2. Click the **Play button ▷** in the top right corner of the VS Code editor to run the script.
3. **Alternatively**, in the Terminal, you can type:
   ```bash
   python drowsiness_detector.py
   ```
4. A window will pop up showing your webcam feed. 
5. Try closing your eyes for 2-3 seconds to test the alarm! 🚨
6. When you are done testing, press the **'Q'** key on your keyboard to close the window.

## How it Works 🧠

* We use **MediaPipe Face Mesh** to find exactly 468 points on your face instantly.
* We specifically grab 6 points around your **Left Eye** and 6 points around your **Right Eye**.
* Using a math formula called **Eye Aspect Ratio (EAR)**, we measure the distance between the top eyelid and bottom eyelid.
* If the EAR drops below a certain threshold (0.25), it means the eye is closed!
* If the eye stays closed for more than 2 seconds, we play a built-in Windows beep sound to wake the driver up! ⏰
