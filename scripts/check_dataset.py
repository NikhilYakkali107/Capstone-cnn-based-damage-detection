import os, glob, cv2, numpy as np, tensorflow as tf
from collections import Counter, defaultdict

MODEL_PATH = r"E:\Capstone\models\four_class_cnn_model.keras"
DATASET = r"E:\Capstone\dataset"
RESCALE = 1.0 / 255      # try 1.0 as well and compare
N = 30                   # images per folder

model = tf.keras.models.load_model(MODEL_PATH)
_, H, W, C = model.input_shape
print("input:", model.input_shape, "output:", model.output_shape)

# gather images per class folder name
files = defaultdict(list)
for ext in ("jpg", "jpeg", "png"):
    for f in glob.glob(os.path.join(DATASET, "**", f"*.{ext}"), recursive=True):
        files[os.path.basename(os.path.dirname(f))].append(f)

for cls, paths in sorted(files.items()):
    counts = Counter()
    for p in paths[:N]:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        if C == 1:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None]
        img = cv2.resize(img, (W, H)).astype("float32") * RESCALE
        counts[int(np.argmax(model.predict(img[None], verbose=0)[0]))] += 1
    print(f"{cls:12s} -> predicted indices: {dict(counts)}")