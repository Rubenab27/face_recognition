import mxnet as mx

print("MXNet version:", mx.__version__)
print("Number of GPUs detected:", mx.context.num_gpus())
