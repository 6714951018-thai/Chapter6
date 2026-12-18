import base64
import io
import re

import torch
from flask import Flask, jsonify, render_template_string, request
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-tiny"  
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading {MODEL_ID} on {DEVICE} ...")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
          "#008080", "#9a6324", "#800000", "#808000", "#000075"]


def normalize_prompt(text: str) -> str:
    """Grounding DINO ต้องการตัวพิมพ์เล็ก และแต่ละวัตถุคั่นด้วยจุด เช่น 'shirt. pants.'"""
    parts = [p.strip().lower() for p in re.split(r"[.,\n]", text) if p.strip()]
    return ". ".join(parts) + "." if parts else ""


@torch.no_grad()
def detect(image: Image.Image, prompt: str, box_thr: float, text_thr: float):
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)
    outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_thr,
        text_threshold=text_thr,
        target_sizes=[image.size[::-1]],
    )[0]
    labels = results.get("text_labels", results["labels"])
    dets = []
    for box, score, label in zip(results["boxes"], results["scores"], labels):
        dets.append({
            "label": str(label),
            "score": round(float(score), 3),
            "box": [round(float(v), 1) for v in box.tolist()],
        })
    return dets


def draw(image: Image.Image, dets):
    out = image.copy()
    d = ImageDraw.Draw(out)
    label_color = {}
    for det in dets:
        color = label_color.setdefault(det["label"], COLORS[len(label_color) % len(COLORS)])
        x1, y1, x2, y2 = det["box"]
        d.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = f'{det["label"]} {det["score"]:.2f}'
        tw = d.textlength(text)
        d.rectangle([x1, max(y1 - 16, 0), x1 + tw + 6, max(y1, 16)], fill=color)
        d.text((x1 + 3, max(y1 - 14, 0)), text, fill="white")
    return out


PAGE = """
<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>Grounding DINO Detector</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; }
  label { display: block; margin-top: 1rem; font-weight: 600; }
  input[type=text] { width: 100%; padding: .5rem; box-sizing: border-box; }
  button { margin-top: 1rem; padding: .6rem 1.4rem; font-size: 1rem; cursor: pointer; }
  img { max-width: 100%; margin-top: 1rem; border: 1px solid #ccc; }
  table { border-collapse: collapse; margin-top: 1rem; }
  td, th { border: 1px solid #ccc; padding: .3rem .7rem; }
  #status { margin-top: 1rem; color: #555; }
</style>
</head>
<body>
<h1>Grounding DINO: ตรวจจับวัตถุด้วยข้อความ</h1>
<p>อัปโหลดภาพ แล้วพิมพ์สิ่งที่อยากหา (ภาษาอังกฤษ คั่นหลายอย่างด้วยจุดหรือคอมมา)</p>

<label>ภาพ</label>
<input type="file" id="file" accept="image/*">

<label>Prompt</label>
<input type="text" id="prompt" value="shirt. pants. shoes. bag.">

<label>Box threshold: <span id="bv">0.35</span></label>
<input type="range" id="box" min="0.05" max="0.9" step="0.05" value="0.35">

<label>Text threshold: <span id="tv">0.25</span></label>
<input type="range" id="text" min="0.05" max="0.9" step="0.05" value="0.25">

<button id="run">ตรวจจับ</button>
<div id="status"></div>
<img id="result" style="display:none">
<div id="table"></div>
<a id="dl" style="display:none" download="result.png">ดาวน์โหลดภาพผลลัพธ์</a>

<script>
const $ = id => document.getElementById(id);
$("box").oninput = e => $("bv").textContent = e.target.value;
$("text").oninput = e => $("tv").textContent = e.target.value;

$("run").onclick = async () => {
  const f = $("file").files[0];
  if (!f) { $("status").textContent = "กรุณาเลือกภาพก่อน"; return; }
  const fd = new FormData();
  fd.append("image", f);
  fd.append("prompt", $("prompt").value);
  fd.append("box_threshold", $("box").value);
  fd.append("text_threshold", $("text").value);
  $("status").textContent = "กำลังประมวลผล...";
  $("run").disabled = true;
  try {
    const res = await fetch("/detect", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "error");
    $("result").src = data.image;
    $("result").style.display = "block";
    $("dl").href = data.image;
    $("dl").style.display = "inline";
    let rows = data.detections.map(d =>
      `<tr><td>${d.label}</td><td>${d.score}</td><td>${d.box.join(", ")}</td></tr>`).join("");
    $("table").innerHTML = data.detections.length
      ? `<table><tr><th>Label</th><th>Score</th><th>Box (x1,y1,x2,y2)</th></tr>${rows}</table>`
      : "ไม่พบวัตถุ ลองลด threshold หรือเปลี่ยน prompt";
    $("status").textContent = `พบ ${data.detections.length} รายการ`;
  } catch (e) {
    $("status").textContent = "ผิดพลาด: " + e.message;
  } finally {
    $("run").disabled = false;
  }
};
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/detect", methods=["POST"])
def detect_route():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="ไม่พบไฟล์ภาพ"), 400
    prompt = normalize_prompt(request.form.get("prompt", ""))
    if not prompt:
        return jsonify(error="กรุณาใส่ prompt"), 400
    try:
        box_thr = float(request.form.get("box_threshold", 0.35))
        text_thr = float(request.form.get("text_threshold", 0.25))
        image = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify(error="อ่านภาพหรือค่า threshold ไม่ได้"), 400

    dets = detect(image, prompt, box_thr, text_thr)
    annotated = draw(image, dets)
    buf = io.BytesIO()
    annotated.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return jsonify(image=f"data:image/png;base64,{b64}", detections=dets, prompt=prompt)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)