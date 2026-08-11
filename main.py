import os
import time
import numpy as np
import requests
import pyaudio
from openwakeword.model import Model
from dotenv import load_dotenv, dotenv_values

load_dotenv()

# -------------------------
# Configuration
# -------------------------

MODELS = {
    "lux": "models/lux.onnx",
    "tenebris": "models/tenebris.onnx",
}

THRESHOLD = 0.5
COOLDOWN = 1.0  # seconds

# -------------------------
# Actions
# -------------------------

def lux():
    if os.getenv("HA_KEY") and os.getenv("HA_URL") and os.getenv("HA_ENTITY"):
        headers = {
            "Authorization": f"Bearer {os.getenv("HA_KEY")}",
            "Content-Type": "application/json",
        }

        requests.post(
            url=f"{os.getenv("HA_URL")}/api/services/light/turn_on",
            json={"entity_id": os.getenv("HA_ENTITY")},
            headers=headers
        )
    else:
        print("HA_KEY / HA_URL / HA_ENTITY missing")

    print("lux")

def tenebris():
    if os.getenv("HA_KEY") and os.getenv("HA_URL") and os.getenv("HA_ENTITY"):
        headers = {
            "Authorization": f"Bearer {os.getenv("HA_KEY")}",
            "Content-Type": "application/json",
        }

        requests.post(
            url=f"{os.getenv("HA_URL")}/api/services/light/turn_off",
            json={"entity_id": os.getenv("HA_ENTITY")},
            headers=headers
        )
    else:
        print("HA_KEY / HA_URL / HA_ENTITY missing")

    print("tenebris")

ACTIONS = {
    "lux": lux,
    "tenebris": tenebris,
}

# -------------------------
# Audio setup
# -------------------------

RATE = 16000
CHANNELS = 1
CHUNK = 1280  # 80 ms at 16 kHz

audio = pyaudio.PyAudio()

stream = audio.open(
    format=pyaudio.paInt16,
    channels=CHANNELS,
    rate=RATE,
    input=True,
    # input_device_index=0,
    frames_per_buffer=CHUNK,
)

# -------------------------
# Load both models
# -------------------------

model = Model(
    wakeword_model_paths=["models/lux.onnx", "models/tenebris.onnx"],
)

# Map the model's returned filename back to our command name.
MODEL_NAMES = {
    path: name
    for name, path in MODELS.items()
}

print("Listening...")

last_activation = 0

try:
    while True:
        data = stream.read(
            CHUNK,
            exception_on_overflow=False,
        )

        audio_frame = np.frombuffer(
            data,
            dtype=np.int16,
        )

        predictions = model.predict(audio_frame)

        # if any(score > 0.01 for score in predictions.values()):
        #     print(predictions)

        now = time.monotonic()

        if now - last_activation < COOLDOWN:
            continue

        for model_name, score in predictions.items():

            if score < THRESHOLD:
                continue

            print(
                f"Detected {model_name} "
                f"(score={score:.2f})"
            )

            ACTIONS[model_name]()

            last_activation = now

            # Don't trigger both commands from the same
            # audio frame.
            break

except KeyboardInterrupt:
    print("\nStopping...")

finally:
    stream.stop_stream()
    stream.close()
    audio.terminate()
