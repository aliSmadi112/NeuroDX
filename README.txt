Fancy BSC Web Interface - Complete
---------------------------------
Features included:
- Modern polished UI with drag & drop, progress, before/after slider, toast notifications, animations.
- Processing: YOLOv8 support (optional) or fallback heatmap using OpenCV.
- PDF report generation (reportlab).
- Download individual files or a ZIP of results.
- Simple AI chat (rule-based/simulated).
- All static assets included in templates (no external file dependencies needed).

Quick start:
1. unzip the package and cd into the folder
2. python -m venv venv
   source venv/bin/activate   # windows: venv\Scripts\activate
3. pip install -r requirements.txt
4. (optional) install ultralytics and place your model at models/bsc_yolov8.pt and enable flags in app.py
   pip install ultralytics
5. python app.py
6. Open http://127.0.0.1:5000 in your browser
