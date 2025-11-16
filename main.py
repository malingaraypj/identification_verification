import os
from fastapi import FastAPI, UploadFile, File  # type: ignore
from verification import extract_face, capture_selfie, verify_faces
from fastapi.middleware.cors import CORSMiddleware  # type: ignore

# 1. Create the app ONCE
app = FastAPI()

# 2. Define your allowed origins
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

# 3. Add the CORS middleware to THAT app
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

# Ensure temp folder exists
if not os.path.exists("temp"):
    os.makedirs("temp")

# 4. Define your routes on the SAME app
@app.post("/verify")
async def verify(id_document: UploadFile = File(...)):
    try:
        # ----------------- Save uploaded document -----------------
        file_bytes = await id_document.read()
        print("Uploaded file size:", len(file_bytes))

        if len(file_bytes) == 0:
            return {"error": "Uploaded file is empty"}

        id_path = f"temp/{id_document.filename}"
        print("Saving file to:", id_path)

        with open(id_path, "wb") as f:
            f.write(file_bytes)

        print("File saved:", os.path.exists(id_path))

        # ----------------- Extract face from ID -----------------
        id_face_path = extract_face(id_path)
        print("ID face extracted:", id_face_path)

        # ----------------- Capture live selfie through webcam -----------------
        # !!! IMPORTANT: See note below !!!
        selfie_path = capture_selfie()
        print("Selfie captured:", selfie_path)

        # ----------------- Verify Faces -----------------
        result = verify_faces(id_face_path, selfie_path)

        return {
            "verified": result.get("verified"),
            "distance": result.get("distance"),
            "threshold": result.get("threshold"),
            "confidence": result.get("confidence", None),
            "message": "Face match successful" if result["verified"] else "Face match failed"
        }

    except Exception as e:
        return {"error": str(e)}
