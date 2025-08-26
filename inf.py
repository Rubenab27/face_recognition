import torch
from torchvision import transforms
from face_alignment import align
from backbones import get_model

# load model
model_name="edgeface_s_gamma_05" # or edgeface_xs_gamma_06
model=get_model(model_name)
checkpoint_path=f'checkpoints/edgeface_s_gamma_05.pt'
model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
model.eval()

transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])

path = 'Friends_Faces'
aligned = align.get_aligned_face(path) # align face
transformed_input = transform(aligned).unsqueeze(0) # preprocessing

# extract embedding
embedding = model(transformed_input)