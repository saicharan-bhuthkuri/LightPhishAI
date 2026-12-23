import onnx
import onnxruntime as ort
import numpy as np

onnx_path = r"c:\users\avula\slk projects\mrs. gaddam lakshmi\lightphishai\lightphishai\model.onnx"

# ✅ Step 1: Check ONNX file
onnx_model = onnx.load(onnx_path)
onnx.checker.check_model(onnx_model)
print("ONNX model is valid ✅")
print("Opset version:", onnx_model.opset_import[0].version)

# ✅ Step 2: Inspect model inputs/outputs
sess = ort.InferenceSession(onnx_path)
print("\nInputs:")
for i in sess.get_inputs():
    print(f" - {i.name} : {i.shape} ({i.type})")

print("\nOutputs:")
for o in sess.get_outputs():
    print(f" - {o.name} : {o.shape} ({o.type})")

# ✅ Step 3: Dummy inference test
url_ids = np.zeros((1,96), dtype=np.int64)
image   = np.zeros((1,3,224,224), dtype=np.float32)
meta    = np.zeros((1,3), dtype=np.float32)

outputs = sess.run(None, {"url_ids": url_ids, "image": image, "metadata": meta})
print("\nInference ran successfully ✅")
print("Output shapes:", [o.shape for o in outputs])
