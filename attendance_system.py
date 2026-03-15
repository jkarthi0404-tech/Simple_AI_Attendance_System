import cv2
import pandas as pd
from datetime import datetime

# Load recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Labels
label_map = {
    0: "dhoni",
    1: "karthi",
    2: "vijay"
}

attendance = pd.DataFrame(columns=["Name", "Time"])

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        id, confidence = recognizer.predict(face)

        if confidence < 50:
            name = label_map.get(id, "Unknown")
        else:
            name = "Unknown"

        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        # Show name above rectangle
        text = f"{name} ({round(confidence,1)})"

        cv2.putText(
            frame,
            text,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0,255,0),
            2
        )

        # Mark attendance once
        if name != "Unknown":
            time_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if name not in attendance["Name"].values:
                attendance.loc[len(attendance)] = [name, time_now]
                print(f"{name} marked present")

    cv2.imshow("AI Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

attendance.to_csv("attendance.csv", index=False)

print("Attendance saved")