import torch
import mxnet as mx

print("---- PyTorch ----")
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

print("\n---- MXNet ----")
print("MXNet version:", mx.__version__)
print("GPUs detected:", mx.context.num_gpus())
