import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import config
from predict import predict
from model import load_model

import gradio as gr

DAMAGE_LABELS = {
    "no_damage":          "No Damage",
    "flooded":            "Flooded Area",
    "fire":               "Fire",
    "collapsed_building": "Collapsed Building",
    "traffic_incident":   "Traffic Incident",
}

DAMAGE_EMOJIS = {
    "no_damage":          "✅",
    "flooded":            "🌊",
    "fire":               "🔥",
    "collapsed_building": "🏚️",
    "traffic_incident":   "🚧",
}

_model = None


def get_model():
    global _model
    if _model is None:
        if os.path.exists(config.MODEL_SAVE_PATH):
            print("Loading model from:", config.MODEL_SAVE_PATH)
            _model = load_model(config.MODEL_SAVE_PATH, device=config.DEVICE)
        else:
            print("WARNING: Trained model not found at", config.MODEL_SAVE_PATH)
            print("Please run src/train.py first to train the model.")
    return _model


def predict_damage(image):
    if image is None:
        return "Please upload an image.", {}

    model = get_model()
    if model is None:
        return (
            "Model not found. Please run `python src/train.py` first to train the model.",
            {}
        )

    result = predict(image, model=model, device=config.DEVICE)

    pred_class = result["class"]
    confidence = result["confidence"]
    emoji = DAMAGE_EMOJIS.get(pred_class, "")
    label = DAMAGE_LABELS.get(pred_class, pred_class)

    summary = (
        f"{emoji}  **{label}**\n\n"
        f"Confidence: **{confidence:.1f}%**"
    )

    probs_display = {
        f"{DAMAGE_EMOJIS.get(c, '')} {DAMAGE_LABELS.get(c, c)}": round(p / 100, 4)
        for c, p in result["probabilities"].items()
    }

    return summary, probs_display


DEFAULT_SERVER_PORT = 7861


def _release_ports_windows(ports: list[int]) -> None:
    """Gradio/Python bu portlari tutuyorsa surecleri sonlandir (WinError 10048 onlemi)."""
    if sys.platform != "win32":
        return
    for port in ports:
        ps = (
            f"$c = Get-NetTCPConnection -LocalPort {port} -State Listen "
            f"-ErrorAction SilentlyContinue; "
            f"if ($c) {{ $c | Select-Object -ExpandProperty OwningProcess -Unique | "
            f"ForEach-Object {{ Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }} }}"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            check=False,
        )


def build_demo():
    with gr.Blocks(title="Post-Disaster Scene Classification") as demo:

        gr.HTML("""
            <div class='header-title'>
                <h1>🚨 Post-Disaster Scene Classification</h1>
            </div>
            <div class='header-sub'>
                <p>ResNet18 Transfer Learning &nbsp;|&nbsp; 5-Class Disaster Detection (AIDER Dataset)</p>
                <p style='font-size:0.9em;'>
                    Upload a disaster scene image to classify it:<br>
                    ✅ <b>No Damage</b> &nbsp;|&nbsp;
                    🌊 <b>Flooded</b> &nbsp;|&nbsp;
                    🔥 <b>Fire</b> &nbsp;|&nbsp;
                    🏚️ <b>Collapsed Building</b> &nbsp;|&nbsp;
                    🚧 <b>Traffic Incident</b>
                </p>
            </div>
        """)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="Upload Disaster Scene Image",
                    height=320
                )
                predict_btn = gr.Button("Classify Scene", variant="primary", size="lg")

            with gr.Column(scale=1):
                result_text = gr.Markdown(
                    label="Prediction Result",
                    elem_classes=["result-box"]
                )
                prob_label = gr.Label(
                    num_top_classes=5,
                    label="Class Probabilities"
                )

        gr.HTML("<hr>")
        gr.HTML("""
            <div style='text-align:center; color:#888; font-size:0.85em;'>
                <b>Classes:</b> &nbsp;
                ✅ No Damage &nbsp;|&nbsp;
                🌊 Flooded Area &nbsp;|&nbsp;
                🔥 Fire &nbsp;|&nbsp;
                🏚️ Collapsed Building &nbsp;|&nbsp;
                🚧 Traffic Incident
            </div>
        """)

        predict_btn.click(
            fn=predict_damage,
            inputs=[image_input],
            outputs=[result_text, prob_label]
        )

        image_input.change(
            fn=predict_damage,
            inputs=[image_input],
            outputs=[result_text, prob_label]
        )

    return demo


if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT", str(DEFAULT_SERVER_PORT)))
    _release_ports_windows([7860, 7861, 7862, 7863, 7864])
    print(f"Gradio: http://127.0.0.1:{port}/  (port {port})")

    demo = build_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(),
    )
