# WAVE

WAVE is a Raspberry Pi prototype for touch-free control of lights and audio. It uses camera frames as feedback for a two-axis pan-and-tilt mount, so the camera can follow a user as they move.

## Architecture

```mermaid
flowchart TD
    A["Camera capture thread"] --> B["Shared frame"]
    B --> C["Vision processing thread"]
    C --> D["Face detection"]
    D --> E["Pan and tilt PID"]
    E --> F["Servo workers and GPIO PWM"]
    F --> A
    D --> G["Face matching"]
    G --> H["Hand gesture rules"]
    H --> I["Audio and lighting controls"]
```

## Key implementation details

- **Closed-loop camera tracking.** The center of the selected face bounding box is the feedback signal. The pan and tilt PID controllers have separate gains, deadbands, and output limits. The PID implementation clamps its integral term. The servo driver uses `pigpio` to send pulse-width commands on BCM GPIO 5 and 13. See [tracking](wave_function.py#L405-L438), [PID](pid.py), and [servo setup](PWMServo.py).
- **Threaded capture, vision, and actuation.** Camera capture and vision processing run in separate Python threads and exchange frames through a shared slot. A tracking thread forwards target positions to servo workers, which apply the pulse-width updates. See [camera pipeline](wave.py#L62-L105) and [servo driver](HwServo.py).
- **Local face detection and matching.** The detection path resizes each frame to 160 × 120 before building a 150 × 150 input blob. OpenCV DNN loads a TensorFlow graph (`.pb`). dlib extracts a descriptor from a face crop and compares it with a reference image using Euclidean distance. The match state helps gate gesture processing. See [model setup](wave_function.py#L151-L159) and [frame processing](wave_function.py#L321-L442).
- **Gesture-to-device control.** MediaPipe supplies hand landmarks. Joint angles, finger direction, and frame counters determine when to trigger an action. See [gesture rules](wave_function.py#L181-L319).

## Implemented behavior

| Input | Action |
| --- | --- |
| Face moves away from the frame center | Pan or tilt updates when the corresponding error exceeds its deadband. |
| Open palm or closed fist | Play or resume audio, or pause it. |
| Point up or down | Raise or lower audio volume. |
| Thumb up or down | Raise or lower the configured smart light's brightness. Lowering past the minimum turns it off. |

## Performance and constraints

The shared frame slot can be overwritten as new frames arrive. Light updates use synchronous HTTP requests in the vision thread and can block processing while a request is in flight. The face-crop coordinate mapping assumes a 640 × 480 capture frame.

The repository does not report measured FPS, end-to-end latency, CPU or memory usage, recognition accuracy, or tracking error and settling time.

## Run on Raspberry Pi

1. Connect a camera, audio output, and two servos using the BCM GPIO assignments above. Start the `pigpiod` daemon and use a session with a display for the OpenCV preview.
2. Make Python 3 and the required imports available: OpenCV (`cv2`), NumPy, dlib, `face_recognition`, MediaPipe, pygame, requests, and pigpio. The repository does not pin package versions.
3. Place the checkout at `/home/pi/wave` or update the absolute model paths in [wave_function.py](wave_function.py). Run from the repository root so the program can find the relative model, image, and audio assets. Use a `default.jpg` containing the intended user's face.
4. To test lighting gestures, configure the local light endpoint in `wave_function.py`.
5. Run the main entry point:

   ```sh
   python3 wave.py
   ```
