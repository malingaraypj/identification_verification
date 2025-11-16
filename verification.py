from deepface import DeepFace  # type: ignore
import cv2  # type: ignore
import uuid
import os

# ------------------- Face Extraction -------------------

def extract_face(image_path):
    try:
        faces = DeepFace.extract_faces(
            img_path=image_path,
            detector_backend="retinaface"
        )
    except Exception as e:
        raise Exception("Could not detect face in ID document. Error: " + str(e))

    if len(faces) == 0:
        raise Exception("No face found in ID document.")

    face = faces[0]["face"]  

    # ---- FIX: Convert float32 → uint8 and scale properly ----
    face = (face * 255).astype("uint8")

    save_path = f"temp/id_face_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(save_path, face)

    return save_path


# ------------------- Webcam Capture -------------------

def capture_selfie():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Webcam not accessible")

    print("Press SPACE to capture a selfie...")

    while True:
        ret, frame = cap.read()
        cv2.imshow("Press SPACE to capture selfie", frame)

        if cv2.waitKey(1) & 0xFF == ord(' '):
            selfie_path = f"temp/selfie_{uuid.uuid4().hex}.jpg"
            cv2.imwrite(selfie_path, frame)
            break

    cap.release()
    cv2.destroyAllWindows()
    return selfie_path


# ------------------- Face Verification -------------------

def verify_faces(id_face_path, selfie_path):
    result = DeepFace.verify(
        img1_path=id_face_path,
        img2_path=selfie_path,
        model_name="ArcFace",
        detector_backend="retinaface",
        enforce_detection=True
    )

    return result
