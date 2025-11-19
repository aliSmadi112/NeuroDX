from flask import Flask, request, jsonify, send_file, send_from_directory, render_template
import os, zipfile, io, cv2
from datetime import datetime
from ultralytics import YOLO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

app = Flask(__name__, template_folder="templates", static_folder="")

# مجلدات التخزين
for folder in ["uploads", "processed", "reports", "models"]:
    os.makedirs(folder, exist_ok=True)

# تحميل YOLOv8
try:
    yolo_model = YOLO("models/bsc_yolov8.pt")  # غيّر المسار لو النموذج في مكان آخر
    print("✅ YOLOv8 model loaded successfully.")
except Exception as e:
    print(f"❌ Failed to load YOLO model: {e}")
    yolo_model = None


def generate_processed(input_path, output_path):
    """تشغيل نموذج YOLOv8 على الصورة"""
    if yolo_model is None:
        raise RuntimeError("YOLOv8 model not available.")

    results = yolo_model(input_path)
    annotated = results[0].plot()
    cv2.imwrite(output_path, annotated)

    boxes = getattr(results[0], "boxes", None)
    if boxes is None or boxes.cls is None or len(boxes) == 0:
        return "No findings detected."

    classes = [yolo_model.names[int(c)] for c in boxes.cls]
    confs = [float(x) for x in boxes.conf]
    return ", ".join(f"{cls} ({conf*100:.1f}%)" for cls, conf in zip(classes, confs))


def generate_pdf_report(image_path, result_text, output_path):
    """إنشاء تقرير PDF"""
    doc = SimpleDocTemplate(output_path, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("<b>BSC - Brain Stroke Diagnosis Report</b>", styles["Title"]),
        Spacer(1, 0.2 * inch),
        Paragraph(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]),
        Spacer(1, 0.2 * inch),
        Paragraph(f"Results: {result_text}", styles["Normal"]),
        Spacer(1, 0.3 * inch)
    ]

    try:
        story.append(RLImage(image_path, width=5 * inch, height=5 * inch))
    except Exception:
        story.append(Paragraph("Image unavailable", styles["Normal"]))

    doc.build(story)


@app.route("/process", methods=["POST"])
def process_image():
    """استقبال الصورة وتشغيل التحليل"""
    try:
        file = request.files.get("image")
        if not file:
            return jsonify({"message": "No image uploaded"}), 400

        filename = file.filename
        input_path = os.path.join("uploads", filename)
        output_path = os.path.join("processed", f"processed_{filename}")
        pdf_path = os.path.join("reports", f"report_{os.path.splitext(filename)[0]}.pdf")

        file.save(input_path)

        result_text = generate_processed(input_path, output_path)
        generate_pdf_report(output_path, result_text, pdf_path)

        return jsonify({
            "original": input_path.replace("\\", "/"),
            "processed": output_path.replace("\\", "/"),
            "pdf": pdf_path.replace("\\", "/"),
            "result_text": result_text
        })

    except Exception as e:
        print(f"❌ Processing failed: {e}")
        return jsonify({"message": f"Processing failed: {str(e)}"}), 500


@app.route("/download/<path:filename>")
def download_file(filename):
    """تحميل ملف واحد"""
    directory = os.path.dirname(filename)
    file = os.path.basename(filename)
    return send_from_directory(directory, file, as_attachment=True)


@app.route("/download_zip")
def download_zip():
    """تحميل عدة ملفات بملف ZIP"""
    files = request.args.getlist("file")
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w") as zipf:
        for f in files:
            if os.path.exists(f):
                zipf.write(f, os.path.basename(f))
    zip_buffer.seek(0)
    return send_file(zip_buffer, as_attachment=True, download_name="BSC_Results.zip", mimetype="application/zip")


@app.route("/chat", methods=["POST"])
def chat():
    """رد بسيط من AI Assistant (وهمي)"""
    data = request.get_json()
    msg = data.get("message", "").lower()
    if "stroke" in msg:
        answer = "The model looks for ischemic or hemorrhagic patterns in MRI scans."
    elif "confidence" in msg:
        answer = "Each detected region includes a confidence percentage from the YOLOv8 output."
    else:
        answer = "This is a demo AI assistant. You can ask about stroke types or confidence levels."
    return jsonify({"response": answer})


@app.route("/")
def home():
    """عرض الواجهة الرئيسية"""
    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
