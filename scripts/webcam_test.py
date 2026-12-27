'''# webcam_test.py  (run inside your venv: E:\Capstone\venv)
import cv2, torch, numpy as np
from torchvision import transforms

# ---- EDIT THESE ----
from my_model import Net                 # your model class from your training script
WEIGHTS = r"E:\Capstone\models\model.pth"  # your saved weights
CLASSES = ["class0", "class1"]           # your real class names, in training order
SIZE = 128                               # input size used in training
MEAN, STD = [0.5]*3, [0.5]*3             # must match training normalization
# --------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Net().to(device)
model.load_state_dict(torch.load(WEIGHTS, map_location=device))
model.eval()

tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV gives BGR
    x = tf(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0]
    i = int(p.argmax())
    cv2.putText(frame, f"{CLASSES[i]} {p[i]:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("ML test (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()'''
# E:\Capstone\scripts\webcam_test.py
import cv2, numpy as np
import tensorflow as tf

# ---- EDIT THESE ----
MODEL_PATH = r"E:\Capstone\models\four_class_cnn_model.keras"  # latest trained model
CLASSES = ["class0", "class1", "class2", "class3"]             # folder names in dataset, alphabetical
RESCALE = 1.0 / 255                                            # use 1.0 if the model has its own Rescaling layer
# --------------------

model = tf.keras.models.load_model(MODEL_PATH)
_, H, W, C = model.input_shape
print("Model input:", model.input_shape, "output:", model.output_shape)

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)        # OpenCV is BGR, Keras trained on RGB
    if C == 1:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None]
    img = cv2.resize(img, (W, H)).astype("float32") * RESCALE
    p = model.predict(img[None], verbose=0)[0]
    i = int(np.argmax(p))
    cv2.putText(frame, f"{CLASSES[i]} {p[i]:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("ML test (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()