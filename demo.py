import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Paths
IMAGE_DIR = r"E:\AI_todo_list\assets\All_images"
TRAIN_FILE = r"E:\AI_todo_list\assets\archive\one-indexed-files-notrash_train.txt"
TEST_FILE = r"E:\AI_todo_list\assets\archive\one-indexed-files-notrash_test.txt"

# Constants
IMAGE_SIZE = (128, 128)

def load_data(txt_file, image_dir):
    images = []
    labels = []

    with open(txt_file, 'r') as file:
        lines = file.read().splitlines()

    for line in lines:
        try:
            img_name, label = line.split()  # 'paper70.jpg', '2'
            img_path = os.path.join(image_dir, img_name)
            print(img_path)

            if not os.path.exists(img_path):
                print(f"[WARNING] Missing: {img_path}")
                continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"[WARNING] Couldn't read image: {img_path}")
                continue

            img = cv2.resize(img, IMAGE_SIZE)
            img = img / 255.0  # Normalize
            images.append(img)
            labels.append(int(label))
        except ValueError:
            print(f"[WARNING] Skipping line: {line}")
            continue

    return np.array(images), np.array(labels)

# Load data
print("[INFO] Loading data...")
x_train, y_train = load_data(TRAIN_FILE, IMAGE_DIR)
x_test, y_test = load_data(TEST_FILE, IMAGE_DIR)

print(f"[INFO] Train samples: {len(x_train)}, Test samples: {len(x_test)}")

if len(x_train) == 0 or len(x_test) == 0:
    raise ValueError("Training or testing data is empty. Please check the image paths and .txt files.")

# Encode labels
le = LabelEncoder()
y_train = to_categorical(le.fit_transform(y_train))
y_test = to_categorical(le.transform(y_test))

# ✅ Save the label classes for later use (for camera detection or deployment)
np.save("classes.npy", le.classes_)  # Save label encoder classes

num_classes = y_train.shape[1]

# Build model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train model
print("[INFO] Training model...")
history = model.fit(x_train, y_train, epochs=10, batch_size=32, validation_data=(x_test, y_test))

# Save model
model.save("model.h5")
print("[INFO] Model saved as model.h5")
