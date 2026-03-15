import cv2
import os
import numpy as np
from PIL import Image

dataset_path = "dataset"

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

faces = []
labels = []

label_map = {}
current_id = 0


for person_name in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person_name)

    # skip if not folder
    if not os.path.isdir(person_path):
        continue

    label_map[current_id] = person_name

    for image_name in os.listdir(person_path):

        image_path = os.path.join(person_path, image_name)

        # open image
        img = Image.open(image_path).convert('L')
        img_np = np.array(img, 'uint8')

        faces_detected = face_cascade.detectMultiScale(img_np)

        for (x, y, w, h) in faces_detected:
            faces.append(img_np[y:y+h, x:x+w])
            labels.append(current_id)

    current_id += 1


recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(faces, np.array(labels))

recognizer.save("trainer/trainer.yml")

print("Model Trained Successfully")
print(label_map)