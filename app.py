import gradio as gr
from ultralytics import YOLO
import os

# Load the model - ensure 'best.pt' is in your root directory
try:
    model = YOLO('best.pt')
except Exception as e:
    print(f"Error loading model: {e}")

def predict(img):
    if img is None:
        return {"error": "No image provided"}
        
    # Perform inference
    results = model(img)
    res = results[0]
    
    # 1. Classification logic (Primary for Aquacare diagnostics)
    if res.probs is not None:
        top_idx = res.probs.top1
        conf = float(res.probs.top1conf)
        label = res.names[top_idx]
        return {"status": "success", "label": label, "confidence": round(conf, 4)}
    
    # 2. Detection logic (Fallback)
    elif res.boxes is not None and len(res.boxes) > 0:
        predictions = []
        for box in res.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            predictions.append({
                "name": res.names[cls_id],
                "confidence": round(conf, 4)
            })
        return {"status": "success", "predictions": predictions}

    return {"status": "no_detections", "message": "Could not analyze image"}

# Create Gradio Interface
demo = gr.Interface(
    fn=predict, 
    inputs=gr.Image(type="pil", label="Upload Aqua Specimen"), 
    outputs="json",
    title="Aquacare Diagnostic System",
    description="Upload an image for automated aquatic health analysis."
)

if __name__ == "__main__":
    # Render assigns a port dynamically via the PORT environment variable
    port = int(os.environ.get("PORT", 7860))
    # '0.0.0.0' is required for the service to be reachable externally
    demo.launch(server_name="0.0.0.0", server_port=port)