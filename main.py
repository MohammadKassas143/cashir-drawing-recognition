import cv2
import os
import sys
from ultralytics import YOLO
from dotenv import load_dotenv

# Local videos: `uv run main.py a.mp4 b.mp4`. No arguments = live NVR stream.
videos = sys.argv[1:]

if videos:
    sources = videos
else:
    # Load the variables from the .env file into the script
    load_dotenv()

    # Fetch the credentials
    username = os.getenv("NVR_USERNAME")
    password = os.getenv("NVR_PASSWORD")
    nvr_ip = os.getenv("NVR_IP")

    if not username or not password:
        print("Error: Missing credentials in .env file.")
        exit(1)

    # Dynamically construct the RTSP URL using an f-string
    sources = [f"rtsp://{username}:{password}@{nvr_ip}:554/cam/realmonitor?channel=1&subtype=1"]

# Drawer area (x1, y1, x2, y2) in this camera's frames. Pick it with `uv run make_crops.py VIDEO`
# on footage at the same resolution as the live stream.
ROI = (0, 290, 220, 426)

# Switch between open and closed only after this many frames in a row agree, so one wrong frame
# is not an alarm. 5 frames = 0.17 s at 30 fps; lower it if the live camera sends fewer.
SWITCH_FRAMES = 5

# Open/closed classifier (YOLO26x-cls). Not in git: trained on store footage. To make it, run this on your own
# crops, then copy runs/classify/drawer_roi/weights/best.pt here as drawer_cls.pt:
# uv run yolo classify train data=crops model=yolo26x-cls.pt epochs=30 imgsz=224 name=drawer_roi exist_ok=True
model = YOLO("drawer_cls.pt")

for source in sources:
    # Never print the RTSP URL, it contains the password
    label = source if videos else f"NVR at {nvr_ip}"
    print(f"Opening {label}...")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: could not open {label}.")
        continue

    print("Watching the drawer... Press 'q' to stop.")

    state, streak = "closed", 0
    while True:
        ret, frame = cap.read()
        if not ret:
            if videos:
                break  # end of file
            print("Waiting for video feed...")
            cv2.waitKey(2000)
            continue

        # Classify just the drawer area
        x1, y1, x2, y2 = ROI
        probs = model(frame[y1:y2, x1:x2], verbose=False)[0].probs
        label = model.names[probs.top1]
        conf = probs.top1conf

        streak = streak + 1 if label != state else 0
        if streak >= SWITCH_FRAMES:
            state, streak = label, 0
        elif streak:
            conf = 1 - conf  # two classes: confidence in the state still shown

        # Red box when open, green when closed
        color = (0, 0, 255) if state == "open" else (0, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{state} {conf:.2f}", (x1 + 4, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Display the result
        cv2.imshow("Cash drawer", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()

cv2.destroyAllWindows()
