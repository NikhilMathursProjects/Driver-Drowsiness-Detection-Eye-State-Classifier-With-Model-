import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import keras

# -------------------------
# Load Model
# -------------------------
model_path = "OPEN_CLOSED_EYES_KAGGLE_second_model_best.keras"
model = keras.saving.load_model(model_path)

arr = ["Sleeping", "Awake"]

# -------------------------
# MediaPipe Init
# -------------------------
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_detection = mp.solutions.face_detection

face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=5)
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))

eye_buffers = {}    # stores predictions for each face index

left_predictions = []
right_predictions = []
total_predictions = []

# -------------------------
# Helper Functions
# -------------------------
def preprocess_eye(img):
    if img is None or img.size == 0:
        return None
    img = img.astype(np.float32)
    return np.expand_dims(img, axis=0)

def get_eye_status(past_frames):
    avg = sum(past_frames) / len(past_frames)
    return 0 if avg < 0.5 else 1

def get_face_center(landmarks, frame_shape):
    h, w = frame_shape[:2]
    xs = [int(l.x * w) for l in landmarks]
    ys = [int(l.y * h) for l in landmarks]
    return int(np.mean(xs)), int(np.mean(ys))

def extract_eye_from_keypoint(image, keypoint, frame, size=20):
    h, w = image.shape[:2]
    x = int(keypoint.x * w)
    y = int(keypoint.y * h)

    x_min = max(0, x - size)
    x_max = min(w, x + size)
    y_min = max(0, y - size)
    y_max = min(h, y + size)

    eye_img = image[y_min:y_max, x_min:x_max]
    cv2.rectangle(frame, (x_min, y_min), (x_max, x_max), (255, 255, 0), 1)

    return cv2.resize(eye_img, (90, 90)) if eye_img.size > 0 else None

def extract_eye_region(image, landmarks, frame, left=True):
    points = [33, 133, 160, 159, 158, 157, 173] if left else [362, 263, 387, 386, 385, 384, 398]

    h, w = image.shape[:2]
    coords = [(int(landmarks[p].x * w), int(landmarks[p].y * h)) for p in points]

    x_min = min(x for x, y in coords) - 10
    x_max = max(x for x, y in coords) + 10
    y_min = min(y for x, y in coords) - 10
    y_max = max(y for x, y in coords) + 10

    eye_img = image[y_min:y_max, x_min:x_max]
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 1)

    return cv2.resize(eye_img, (90, 90)) if eye_img.size > 0 else None


# -------------------------
# Video Capture
# -------------------------
# video_path='' #whatever video you want to test it on!
# cap = cv2.VideoCapture(video_path)
cap = cv2.VideoCapture(0)

fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Detected Video FPS: {fps:.2f}")
skip_frames = int(fps) if fps > 0 else 5
frame_counter = 0


# -------------------------
# Main Loop
# -------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    results = face_mesh.process(rgb)
    faces_found = False

    left_eye = None
    right_eye = None
    idx = 0
    cx = cy = 0

    if results.multi_face_landmarks:
        faces_found = True

        for idx, face_landmarks in enumerate(results.multi_face_landmarks):
            # Extract both eyes
            left_eye = extract_eye_region(gray, face_landmarks.landmark, frame, left=True)
            right_eye = extract_eye_region(gray, face_landmarks.landmark, frame, left=False)

            # Face center for displaying text
            cx, cy = get_face_center(face_landmarks.landmark, gray.shape)

            # Draw face mesh
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )

    else:
        detection_results = face_detection.process(rgb)
        if detection_results.detections:
            for idx, det in enumerate(detection_results.detections):
                left_eye = extract_eye_from_keypoint(gray, det.location_data.relative_keypoints[0], frame)
                right_eye = extract_eye_from_keypoint(gray, det.location_data.relative_keypoints[1], frame)

                bbox = det.location_data.relative_bounding_box
                h, w = gray.shape[:2]
                cx = int((bbox.xmin + bbox.width / 2) * w)
                cy = int((bbox.ymin + bbox.height / 2) * h)


    # -------------------------
    # Predict + Display Eyes
    # -------------------------
    for side, eye_img in [('left', left_eye), ('right', right_eye)]:
        if eye_img is not None:
            # Enhance
            eye_img_clahe = clahe.apply(eye_img)
            eye_rgb = cv2.cvtColor(eye_img_clahe, cv2.COLOR_GRAY2RGB)

            # Show eye window
            cv2.imshow(f"{side}_eye_face_{idx}", eye_rgb)

            # Prepare for prediction
            eye_input = preprocess_eye(eye_rgb)

            if eye_input is not None:
                if idx not in eye_buffers:
                    eye_buffers[idx] = {
                        'left': deque(maxlen=5),
                        'right': deque(maxlen=5),
                        'left_img': deque(maxlen=5),
                        'right_img': deque(maxlen=5)
                    }

                # Predict only every skip_frames frames
                if frame_counter % skip_frames == 0:
                    pred = model.predict(eye_input)[0][0]
                    eye_buffers[idx][side].append(pred)
                    eye_buffers[idx][f"{side}_img"].append(eye_input)
                    (left_predictions if side == "left" else right_predictions).append(pred)

    # -------------------------
    # Final Status
    # -------------------------
    if idx in eye_buffers:
        left_q = eye_buffers[idx]['left']
        right_q = eye_buffers[idx]['right']

        if len(left_q) == 5 and len(right_q) == 5:
            left_status = get_eye_status(left_q)
            right_status = get_eye_status(right_q)
            final_status = arr[left_status or right_status]
            total_predictions.append(left_status or right_status)
        else:
            final_status = "Analyzing..."

        color = (0, 0, 255) if final_status == "Sleeping" else (0, 255, 0)
        cv2.putText(frame, final_status, (cx - 10, cy - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # -------------------------
    # Show Main Frame
    # -------------------------
    cv2.imshow("Main Frame", frame)

    frame_counter += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Finished processing the video.")
