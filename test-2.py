import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.preprocessing import LabelEncoder
import os

# Load the trained model
model = load_model(r"E:\AI_todo_list\model.h5")

# Label decoder (Assuming you saved the same order)
label_encoder = LabelEncoder()

label_encoder.classes_ = np.load(r"E:\AI_todo_list\classes.npy", allow_pickle=True)

# Constants
IMAGE_SIZE = (128, 128)

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERROR] Cannot open camera.")
    exit()

print("[INFO] Press 'q' to exit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to grab frame.")
        break

    # Resize and normalize frame
    input_img = cv2.resize(frame, IMAGE_SIZE)
    input_img = input_img / 255.0
    input_img = np.expand_dims(input_img, axis=0)

    # Prediction
    predictions = model.predict(input_img)
    class_index = np.argmax(predictions)
    class_label = label_encoder.inverse_transform([class_index])[0]
    confidence = np.max(predictions)

    # Display result
    cv2.putText(frame, f"{class_label} ({confidence*100:.2f}%)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Real-Time Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
