
import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import keras

st.set_page_config(page_title="Eye State Classifier", layout="centered")
st.title("Eye State Classifier")

left_predictions = []
right_predictions = []
total_predictions = []

model_path = "C:\\Users\\user\\Downloads\\OPEN_CLOSED_EYES_KAGGLE_second_model_best.keras"
model = keras.saving.load_model(model_path)

arr = ["Sleeping", "Awake"]

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_detection = mp.solutions.face_detection

face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=5)
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
eye_buffers = {}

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
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 255, 0), 1)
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
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color=(0, 255, 0), thickness=1)
    return cv2.resize(eye_img, (90, 90)) if eye_img.size > 0 else None

frame_display = st.image([])
left_eye_display = st.image([])
right_eye_display = st.image([])

video_path = "C:\\Users\\user\\Videos\\Screen Recordings\\Sleeping_car7.mp4"
# cap = cv2.VideoCapture(video_path)
cap = cv2.VideoCapture(0)

fps = cap.get(cv2.CAP_PROP_FPS)
st.write(f"Detected Video FPS: `{fps:.2f}`")
skip_frames = int(fps) if fps > 0 else 5
frame_counter = 0


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    results = face_mesh.process(rgb)
    faces_found = False

    if results.multi_face_landmarks:
        faces_found = True
        for idx, face_landmarks in enumerate(results.multi_face_landmarks):
            left_eye = extract_eye_region(gray, face_landmarks.landmark, frame, left=True)
            right_eye = extract_eye_region(gray, face_landmarks.landmark, frame, left=False)
            cx, cy = get_face_center(face_landmarks.landmark, gray.shape)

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

    # Display and Predict
    for side, eye_img, eye_display, eye_key in [('left', left_eye, left_eye_display, 0), ('right', right_eye, right_eye_display, 1)]:
        if eye_img is not None:
            eye_img = clahe.apply(eye_img)
            eye_img = cv2.cvtColor(eye_img, cv2.COLOR_GRAY2RGB)
            eye_display.image(eye_img, caption=f"{side.title()} Eye", channels="RGB")

            eye_input = preprocess_eye(eye_img)

            if eye_input is not None:
                if idx not in eye_buffers:
                    eye_buffers[idx] = {
                        'left': deque(maxlen=5),
                        'right': deque(maxlen=5),
                        'left_img': deque(maxlen=5),
                        'right_img': deque(maxlen=5)
                    }

                if frame_counter % skip_frames == 0:
                    pred = model.predict(eye_input)[0][0]
                    eye_buffers[idx][side].append(pred)
                    eye_buffers[idx][f"{side}_img"].append(eye_input)
                    (left_predictions if side == "left" else right_predictions).append(pred)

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
        cv2.putText(frame, final_status, (cx - 10, cy - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_display.image(frame_rgb, channels="RGB")

    frame_counter += 1

cap.release()
st.success("✅ Finished processing the video!")
