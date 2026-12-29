best.pt is the original PyTorch checkpoint.
best.onnx is the exported detector supplied in the original browser demo.
metadata.json stores the labels in model output order and final test scores.
manifest.json lists the model file digests.

Input is normalized float32 RGB in NCHW order, 1 x 3 x 640 x 640.
Output is 1 x 34 x 8400, with four box coordinates followed by 30 class scores.
Boxes use center x, center y, width and height measured on the padded input.
Use the class order in metadata.json. Never sort these labels numerically.
