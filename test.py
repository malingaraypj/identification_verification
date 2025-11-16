from deepface import DeepFace # type: ignore

img = "my_photo.png"   # put exact path
print("Testing:", img)

try:
    obj = DeepFace.verify(img, img)
    print("Success:", obj)
except Exception as e:
    print("Error:", e)
