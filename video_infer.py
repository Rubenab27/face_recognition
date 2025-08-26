import cv2
import torch
import numpy as np
from mtcnn import MTCNN
from backbones import get_model
from face_alignment import align  # ✅ import directly
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms
from PIL import Image
from face_alignment.align import get_aligned_face2 # ✅ import directly

# CONFIG
VIDEO_PATH = "friends_clip.mp4"
EMBEDDINGS_FILE = "emb.npz"
MODEL_NAME = "edgeface_s_gamma_05"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIM_THRESHOLD = 0.4

# Load model
model = get_model(MODEL_NAME).to(DEVICE)
state = torch.load(f"checkpoints/{MODEL_NAME}.pt", map_location="cpu")
model.load_state_dict(state)
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

# Load reference embeddings
ref_data = np.load(EMBEDDINGS_FILE)
ref_embeddings = {k: ref_data[k] for k in ref_data.files}

# Initialize detector
detector = MTCNN(min_face_size=40, scale_factor=0.709, steps_threshold=[0.6, 0.7, 0.7])

def get_face_embedding(face_img):
    if isinstance(face_img, np.ndarray):
        img = Image.fromarray(face_img)
    elif isinstance(face_img, Image.Image):
        img = face_img
    else:
        raise TypeError("face_img must be numpy.ndarray or PIL.Image")

    x = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model(x)
    return emb.cpu().numpy().squeeze()


def match_face(embedding, ref_embeddings, threshold=SIM_THRESHOLD):
    for name, ref_emb in ref_embeddings.items():
        sim = cosine_similarity(embedding.reshape(1, -1), ref_emb.reshape(1, -1))[0][0]
        if sim > threshold:
            return name
    return "Unknown"

# --- Process video ---
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise Exception(f"Failed to open video: {VIDEO_PATH}")

print("Running on:", next(model.parameters()).device)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to PIL for align_multi
    frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # ✅ try fast align_multi first
    bboxes, aligned_faces = get_aligned_face2(None, frame_pil)

    # ✅ if nothing found, fallback to raw MTCNN detect_faces
    if len(bboxes) == 0 or len(aligned_faces) == 0:
        detections = detector.detect_faces(frame)
        bboxes, aligned_faces = [], []
        for d in detections:
            x, y, w, h = d['box']
            x1, y1, x2, y2 = x, y, x + w, y + h
            bboxes.append([x1, y1, x2, y2])
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size > 0:
                face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
                aligned_faces.append(face_pil)

    # --- recognition + drawing ---
    for bbox, face in zip(bboxes, aligned_faces):
        if face is None:
            continue

        emb = get_face_embedding(face)
        name = match_face(emb, ref_embeddings)

        x1, y1, x2, y2 = map(int, bbox[:4])
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, name, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
