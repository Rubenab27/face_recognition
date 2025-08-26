import os
import torch
from torchvision import transforms
from face_alignment import align
from backbones import get_model
import numpy as np

# CONFIG
MODEL_NAME = "edgeface_s_gamma_05"
CHECKPOINT = f"checkpoints/{MODEL_NAME}.pt"
IMAGE_DIR = "Friends_Faces"   
OUTFILE = "emb.npz"

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load model
model = get_model(MODEL_NAME).to(device)
state = torch.load(CHECKPOINT, map_location="cpu")
model.load_state_dict(state)
model.eval()

# preprocessing (same as repo)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])
    
embeddings = {}
failed = []

with torch.no_grad():
    for fn in sorted(os.listdir(IMAGE_DIR)):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(IMAGE_DIR, fn)
        aligned = align.get_aligned_face(path) 
        if aligned is None:
            failed.append(fn)
            continue
        x = transform(aligned).unsqueeze(0).to(device) 
        emb = model(x)
        emb = emb.cpu().numpy().squeeze()
        embeddings[fn] = emb
                    
# save as .npz
np.savez_compressed(OUTFILE, **embeddings)
print(f"Saved {len(embeddings)} embeddings to {OUTFILE}")
if failed:
    print(f"Skipped {len(failed)} images (face not detected):", failed[:10])
