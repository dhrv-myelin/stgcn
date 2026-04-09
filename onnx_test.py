import onnxruntime as ort
import numpy as np

# Load ONNX model
session = ort.InferenceSession("./test/stgcn_fixed_17kp.onnx")

# Create a dummy input tensor of shape (1, 2, 64, 17, 3)
input_tensor = np.random.rand(1, 2, 64, 17, 3).astype(np.float32)

# Get the input name for the model
input_name = session.get_inputs()[0].name

# Run the inference
outputs = session.run(None, {input_name: input_tensor})

# Print the output tensor
print("Output Tensor:")
print(outputs.shape)
print("Output Shape:", outputs[0].shape)
