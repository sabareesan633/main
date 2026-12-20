"""
Voice-Commanded Pick & Place — Normal Camera + ToF Sensor Version
====================================================================
Cheaper alternative to the RealSense depth-camera pipeline.

Idea:
    A normal camera (webcam) cannot measure distance, only direction.
    So instead of computing a full (x, y, z), this script:

      1. Listens for a voice command, gets object name + destination
      2. Runs YOLO on the normal camera to find the object in the image
      3. Converts the object's pixel position into an AIM ANGLE
         (how far left/right and up/down the arm must turn to point
         straight at the object) using the camera's field of view
      4. Sends "AIM,<pan_deg>,<tilt_deg>,<DEST>\n" to the C controller

    The C controller (arm_controller_tof.c) then turns to that angle
    and creeps forward, reading a ToF distance sensor mounted on the
    gripper, until it is close enough to grip the object. This is
    "visual servoing + range sensing" instead of one-shot 3D depth.

Hardware : Any USB webcam + VL53L1X ToF sensor (mounted on the gripper,
           wired to the arm controller's microcontroller, not this PC)
Libraries: ultralytics (YOLOv8), opencv-python, pyserial,
           SpeechRecognition + pyaudio

Install:
    pip install ultralytics opencv-python pyserial SpeechRecognition pyaudio

Run:
    python webcam_tof_pick.py --port /dev/ttyUSB0
"""

import argparse
import time

import cv2
import serial
import speech_recognition as sr
from ultralytics import YOLO

# Typical laptop/USB webcam field of view — measure or look up your camera's
# actual FOV for better accuracy (cheap webcams: 55-70 deg horizontal is common)
CAMERA_HFOV_DEG = 60.0
CAMERA_VFOV_DEG = 45.0

KNOWN_OBJECTS = ["bottle", "cup", "box", "phone", "remote", "apple", "book"]
BOX_KEYWORDS  = ["box", "basket", "bin", "container"]
USER_KEYWORDS = ["me", "bring", "give", "hand", "here"]


# ---------------------------------------------------------------------------
# Voice command (same approach as the depth-camera version)
# ---------------------------------------------------------------------------

def listen_for_command(recognizer, mic):
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        print("Listening...")
        audio = recognizer.listen(source, timeout=8, phrase_time_limit=6)
    try:
        text = recognizer.recognize_google(audio)
        print(f"Heard: \"{text}\"")
        return text.lower()
    except (sr.UnknownValueError, sr.RequestError) as err:
        print(f"Speech not understood: {err}")
        return None


def parse_command(text):
    if text is None:
        return None, None
    object_name = next((n for n in KNOWN_OBJECTS if n in text), None)
    destination = "USER" if any(w in text for w in USER_KEYWORDS) else "BOX"
    return object_name, destination


# ---------------------------------------------------------------------------
# Vision: find the object in a normal frame, convert to aim angles
# ---------------------------------------------------------------------------

def find_object_aim_angles(model, frame, target_name, conf_thresh=0.45):
    """
    Runs YOLO on a plain color frame (no depth). Returns (pan_deg, tilt_deg)
    describing how far the arm must turn to point at the object, measured
    from the camera's optical center. Positive pan = object is to the right.
    Positive tilt = object is above center. Returns None if not found.
    """
    h, w = frame.shape[:2]
    results = model.predict(frame, conf=conf_thresh, verbose=False)[0]

    best_box, best_conf = None, 0.0
    for box in results.boxes:
        cls_name = model.names[int(box.cls[0])].lower()
        conf = float(box.conf[0])
        if target_name in cls_name and conf > best_conf:
            best_conf = conf
            best_box = box.xyxy[0].tolist()

    if best_box is None:
        return None

    x1, y1, x2, y2 = best_box
    obj_cx = (x1 + x2) / 2.0
    obj_cy = (y1 + y2) / 2.0

    offset_x = obj_cx - (w / 2.0)   # pixels right of center
    offset_y = (h / 2.0) - obj_cy   # pixels above center (flip y)

    pan_deg  = (offset_x / (w / 2.0)) * (CAMERA_HFOV_DEG / 2.0)
    tilt_deg = (offset_y / (h / 2.0)) * (CAMERA_VFOV_DEG / 2.0)

    print(f"Found '{target_name}' (conf {best_conf:.2f})  "
          f"pan={pan_deg:+.1f}deg  tilt={tilt_deg:+.1f}deg")
    return (pan_deg, tilt_deg)


# ---------------------------------------------------------------------------
# Serial link
# ---------------------------------------------------------------------------

def send_aim_command(ser, pan_deg, tilt_deg, destination):
    msg = f"AIM,{pan_deg:.2f},{tilt_deg:.2f},{destination}\n"
    ser.write(msg.encode("utf-8"))
    print(f"-> Sent: {msg.strip()}")

    # The controller streams progress lines while it creeps forward using
    # the ToF sensor, ending with "DONE" or "ABORT,<reason>"
    while True:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        print(f"<- Controller: {line}")
        if line.startswith("DONE") or line.startswith("ABORT"):
            break


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--model", default="yolov8n.pt")
    args = parser.parse_args()

    print("Loading YOLO model...")
    model = YOLO(args.model)

    print(f"Opening webcam {args.camera}...")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    print(f"Opening serial port {args.port} @ {args.baud}...")
    ser = serial.Serial(args.port, args.baud, timeout=5)
    time.sleep(2)

    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    try:
        while True:
            text = listen_for_command(recognizer, mic)
            object_name, destination = parse_command(text)

            if object_name is None:
                print("No known object name heard. Try again.\n")
                continue

            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.\n")
                continue

            aim = find_object_aim_angles(model, frame, object_name)
            if aim is None:
                print(f"Could not see '{object_name}' in frame.\n")
                continue

            pan_deg, tilt_deg = aim
            send_aim_command(ser, pan_deg, tilt_deg, destination)
            print()

    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        cap.release()
        ser.close()


if __name__ == "__main__":
    main()
