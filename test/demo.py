# #Audio file formate
# #.mp3
# #.flac
# #.wav (Largest file with exact quality)
#
# import wave
#
# obj = wave.open("D:\\AI_todo_list\\assets\\sample.wav", "rb")
# # print(obj.getnchannels())
# # print(obj.getsampwidth())
# # print(obj.getframerate())
# print(obj.getnframes())
# # print(obj.getparams())
#
# t_audio = obj.getnframes() / obj.getframerate()
#
# print(t_audio)
#
# frames = obj.readframes(-1)
# print(type(frames), type(frames[0]))
# print(len(frames))
# print(len(frames)/4)
#
# obj.close()
#
# obj_new = wave.open("D:\\AI_todo_list\\assets\\sample1.wav", "wb")
# obj_new.setnchannels(1)
# obj_new.setsampwidth(2)
# obj_new.setframerate(16000.0)
#
# obj_new.writeframes(frames)
# obj_new.close()
#
# import matplotlib.pyplot as plt
# import numpy


import wave
import numpy as np
import matplotlib.pyplot as plt


# Function to save the inverted audio
def save_inverted_audio(original_file_path, inverted_file_path):
    # Open the original WAV file
    obj = wave.open(original_file_path, "rb")

    # Get the parameters
    n_channels = obj.getnchannels()
    samp_width = obj.getsampwidth()
    frame_rate = obj.getframerate()
    n_frames = obj.getnframes()

    # Read the frames
    frames = obj.readframes(n_frames)
    obj.close()

    # Convert frames to numpy array
    if samp_width == 1:
        dtype = np.uint8  # 8-bit audio
    elif samp_width == 2:
        dtype = np.int16  # 16-bit audio
    else:
        raise ValueError("Unsupported sample width")

    audio_data = np.frombuffer(frames, dtype=dtype)

    # If stereo, take only one channel for processing
    if n_channels == 2:
        audio_data = audio_data[::2]

    # Invert the audio data
    inverted_audio_data = -audio_data

    # Convert inverted audio data back to bytes
    inverted_frames = inverted_audio_data.tobytes()

    # Save the inverted audio data to a new WAV file
    with wave.open(inverted_file_path, "wb") as obj_new:
        obj_new.setnchannels(1)  # Assuming mono for simplicity
        obj_new.setsampwidth(samp_width)
        obj_new.setframerate(frame_rate)
        obj_new.writeframes(inverted_frames)

# File paths
original_file_path = "D:\\AI_todo_list\\assets\\sample.wav"
inverted_file_path = "D:\\AI_todo_list\\assets\\sample_inverted.wav"

# Save the inverted audio
save_inverted_audio(original_file_path, inverted_file_path)


# Plotting the original and inverted audio data for visualization
def plot_audio(file_path, title, subplot_position):
    obj = wave.open(file_path, "rb")
    n_frames = obj.getnframes()
    frames = obj.readframes(n_frames)
    samp_width = obj.getsampwidth()
    n_channels = obj.getnchannels()
    obj.close()

    if samp_width == 1:
        dtype = np.uint8
    elif samp_width == 2:
        dtype = np.int16
    audio_data = np.frombuffer(frames, dtype=dtype)

    if n_channels == 2:
        audio_data = audio_data[::2]

    plt.subplot(2, 1, subplot_position)
    plt.plot(audio_data)
    plt.title(title)
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")


# Plot the original and inverted audio data
plt.figure(figsize=(12, 6))
plot_audio(original_file_path, "Original Audio Waveform", 1)
plot_audio(inverted_file_path, "Inverted Audio Waveform", 2)
plt.tight_layout()
plt.show()
