import os
import wave
import pyaudio
import json
from datetime import datetime

# Directory for saving recordings
SAVE_DIR = "recordings"
LABEL_FILE = "labels.json"

# Create directories if they do not exist
os.makedirs(SAVE_DIR, exist_ok=True)

# Initialize PyAudio
p = pyaudio.PyAudio()


def record_audio(filename, duration=5):
    """Record audio for a given duration and save it to the specified filename."""
    print(f"Recording for {duration} seconds...")
    stream = p.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=16000,
                    input=True,
                    frames_per_buffer=1024)

    frames = []

    for _ in range(0, int(16000 / 1024 * duration)):
        data = stream.read(1024)
        frames.append(data)

    print("Recording finished.")
    stream.stop_stream()
    stream.close()

    # Save the recorded audio
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
        wf.setframerate(16000)
        wf.writeframes(b''.join(frames))


def save_label(filename, label):
    """Save the label information to a JSON file."""
    if os.path.exists(LABEL_FILE):
        with open(LABEL_FILE, 'r') as f:
            labels = json.load(f)
    else:
        labels = {}

    labels[filename] = label

    with open(LABEL_FILE, 'w') as f:
        json.dump(labels, f, indent=4)


def main():
    print("Welcome to the Dataset Creator")

    while True:
        # Generate a unique filename based on the current timestamp
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = os.path.join(SAVE_DIR, f"recording_{timestamp}.wav")

        # Record audio
        record_audio(filename, duration=5)  # Record for 5 seconds

        # Get label from user
        label = input("Enter label for this recording: ")

        # Save label
        save_label(filename, label)

        # Ask if the user wants to record another sample
        another = input("Do you want to record another sample? (y/n): ")
        if another.lower() != 'y':
            break

    p.terminate()


if __name__ == "__main__":
    main()
