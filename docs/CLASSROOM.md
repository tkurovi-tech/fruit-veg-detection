# Two-minute classroom demonstration

1. **First 20 seconds.** Open the local app. Point to CPU ready. Explain that the model was trained on a GPU and exported to ONNX, so the browser can run it on the laptop CPU.
2. **Next 30 seconds.** Load a short video of produce. Pause on a clear frame. Identify a bounding box, class label and confidence score. The class names are the original dataset codes.
3. **Next 25 seconds.** Change confidence from 25% to 70%. Explain which detections disappear. Raising the threshold can remove false positives and also miss real objects.
4. **Next 25 seconds.** Show the model report. The detector was tested on 1,568 held-out images. Precision was 66.47%, recall 66.76% and mAP50 67.64%. mAP50–95 was 41.64% because it also measures performance at tighter overlap thresholds.
5. **Last 20 seconds.** Save a frame or CSV. Mention the limitations. A frame count can include the same item that appeared in the previous frame. The demo samples video frames and does not track individual items.

Use a locally saved video that you have permission to show. Test the presentation laptop beforehand. The actual frame rate depends on the CPU, browser and resolution.
