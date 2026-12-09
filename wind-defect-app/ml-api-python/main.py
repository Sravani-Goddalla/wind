import os
import json
import time
import shutil
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fpdf import FPDF
from datetime import datetime
from advanced_combined_inference import AdvancedCombinedWindTurbineInference
from fastapi.responses import JSONResponse
from fastapi import UploadFile, File
from fastapi.responses import JSONResponse
import os, time, shutil, asyncio
from typing import List
from gan import inspection_guard  # US-GAN-05: synthetic images never reach inspection results or reports
from gan import active_model  # US-GAN-08: verified active model versions (activation = service restart only)

# Global progress tracker
PROGRESS_TRACKER = {}


# ------------------ FastAPI App ------------------
app = FastAPI()

# Global progress tracker
PROGRESS_TRACKER = {"total": 0, "processed": 0, "percentage": 0}

# ------------------ CORS Setup ------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ Directories ------------------
BASE_DIR = os.getcwd()
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs_new")
RESULTS_FILE = os.path.join(BASE_DIR, "results_log.json")
REPORT_FILE = os.path.join(BASE_DIR, "reports.json")
SUPERVISOR_FILE = os.path.join(BASE_DIR, "supervisors.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------ Utility Functions ------------------
def load_json(path):
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)

# ------------------ Initialize Model ------------------
print("🚀 Loading Advanced Wind Turbine Models...")
# US-GAN-08: active.json -> versions -> file exists -> SHA-256 verified -> load. Any failure refuses startup.
ACTIVE_MODELS = active_model.resolve_active()
MODEL_VERSIONS = active_model.public_versions(ACTIVE_MODELS)
model = AdvancedCombinedWindTurbineInference(
    components_model_path=ACTIVE_MODELS["components"]["weights_path"],
    anomaly_model_path=ACTIVE_MODELS["anomaly"]["weights_path"],
    slice_size=1024
)
print("✅ Models loaded successfully!")

# ---------- A tiny helper subclass for a pro header/footer ----------
class ReportPDF(FPDF):
    def __init__(self, *args, logo_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.logo_path = logo_path

    def header(self):
        # Title (left)
        self.set_font("Arial", "B", 16)
        self.set_text_color(20, 20, 20)
        self.cell(0, 10, "Advanced Wind Turbine Defect Report", ln=0, align="L")

        # Logo (right)
        if self.logo_path:
            try:
                # Place logo on the same line, right aligned
                self.image(self.logo_path, x=self.w - 42, y=10, w=30)
            except Exception:
                pass

        # Move to next line, add divider
        self.ln(12)
        self.set_draw_color(200, 200, 200)
        self.line(x1=10, y1=self.get_y(), x2=self.w - 10, y2=self.get_y())
        self.ln(6)

    def footer(self):
        self.set_y(-15)
        self.set_draw_color(230, 230, 230)
        self.line(10, self.get_y(), self.w - 10, self.get_y())
        self.set_y(-12)
        self.set_font("Arial", "", 9)
        self.set_text_color(120, 120, 120)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        self.cell(0, 10, f"Generated: {ts}   |   Page {self.page_no()}", 0, 0, "C")

# ---------- PDF Generator ----------
class ReportPDF(FPDF):
    def header(self):
        pass  # We handle header manually inside create_pdf_report()
# ---------- PDF Generator ----------
def create_pdf_report(result, image_path, pdf_path):
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(12, 15, 12)
    pdf.add_page()

    # ---------- Header: Accenture (left), Title (center), Suzlon (right) ----------
    accenture_logo = "assets/Accenture-logo.png"
    suzlon_logo = "assets/suzlon-logo.png"
    title = "Advanced Wind Turbine Defect Report"

    try:
        pdf.image(accenture_logo, x=pdf.l_margin, y=3, w=35)
    except Exception:
        print("⚠️ Accenture logo missing or path incorrect.")

    pdf.set_font("Arial", "B", 16)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 20, title, border=0, ln=0, align="C")

    try:
        logo_w = 35
        x_right = pdf.w - pdf.r_margin - logo_w
        pdf.image(suzlon_logo, x=x_right, y=10, w=logo_w)
    except Exception:
        print("⚠️ Suzlon logo missing or path incorrect.")

    pdf.ln(18)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(8)

    # ---------- Session & KPI Summary ----------
    session_id = result.get("session_id", "N/A")
    total_components = result["summary"].get("total_components", 0)
    total_anomalies = result["summary"].get("total_anomalies", 0)
    assoc = result["summary"].get("associated_anomalies", 0)
    unassoc = result["summary"].get("unassociated_anomalies", 0)

    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 6, f"Session ID: {session_id}", ln=True)
    pdf.ln(3)

    start_x = pdf.get_x()
    y = pdf.get_y()
    card_w = (pdf.w - pdf.l_margin - pdf.r_margin - 9) / 4  # 4 cards
    card_h = 22
    gap = 3

    def card(x, title, value, fill_rgb):
        pdf.set_xy(x, y)
        pdf.set_fill_color(*fill_rgb)
        pdf.set_draw_color(230, 230, 230)
        pdf.rect(x, y, card_w, card_h, style="DF")
        pdf.set_xy(x, y + 5)
        pdf.set_text_color(70, 70, 70)
        pdf.set_font("Arial", "", 9)
        pdf.cell(card_w, 5, title, 0, 2, "C")
        pdf.set_font("Arial", "B", 14)
        pdf.set_text_color(20, 20, 20)
        pdf.cell(card_w, 8, str(value), 0, 0, "C")

    x0 = pdf.l_margin
    card(x0 + 0*(card_w+gap), "Total Components", total_components, (234, 242, 255))
    card(x0 + 1*(card_w+gap), "Total Anomalies",  total_anomalies, (254, 241, 234))
    #card(x0 + 2*(card_w+gap), "Associated",       assoc,           (237, 250, 241))
    #card(x0 + 3*(card_w+gap), "Unassociated",     unassoc,         (246, 246, 246))
    pdf.ln(card_h + 8)

    # ---------- Annotated Image ----------
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 7, "Annotated Image", ln=True)
    pdf.ln(2)
    try:
        content_w = pdf.w - pdf.l_margin - pdf.r_margin
        pdf.image(image_path, x=pdf.l_margin, w=content_w)
    except Exception:
        pdf.set_font("Arial", "", 10)
        pdf.set_text_color(200, 0, 0)
        pdf.cell(0, 6, "⚠️ Image could not be loaded.", ln=True)
    pdf.ln(6)

    # ---------- Table: Detected Anomalies, Severity & Associations ----------
    def _severity_from_conf(conf_pct: float) -> str:
        if conf_pct >= 65:
            return "High"
        elif conf_pct >= 50:
            return "Medium"
        else:
            return "Low"

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Detected Anomalies and Associations", ln=True)
    pdf.ln(2)

    # Fit to content width (~186mm at A4 with your margins)
    # Location, Tower ID, Detected Anomalies, Severity, Associations
    col_w = [40, 20, 70, 26, 30]
    row_h = 9
    headers = ["Location", "Tower ID", "Detected Anomalies", "Severity", "Associations"]

    pdf.set_font("Arial", "B", 11)
    pdf.set_fill_color(230, 230, 230)
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], row_h, h, border=1, ln=0, align="C", fill=True)
    pdf.ln(row_h)

    pdf.set_font("Arial", "", 11)
    fill = False
    for assoc_row in result.get("associations", []):
        anomaly = assoc_row["anomaly"]
        component = assoc_row.get("component", {})
        comp_name = component.get("class", "unassociated")

        conf_pct = (anomaly.get("confidence", 0.0) or 0.0) * 100.0
        anomaly_text = f"{anomaly.get('class', 'unknown')} ({conf_pct:.1f}%)"
        severity = _severity_from_conf(conf_pct)

        # Alternating row fill
        if fill:
            pdf.set_fill_color(248, 248, 248)
        else:
            pdf.set_fill_color(255, 255, 255)

        pdf.cell(col_w[0], row_h, "",          border=1, align="L", fill=True)  # Location (blank or set if you have it)
        pdf.cell(col_w[1], row_h, "1",         border=1, align="C", fill=True)  # Tower ID (replace "1" if dynamic)
        pdf.cell(col_w[2], row_h, anomaly_text, border=1, align="L", fill=True)
        pdf.cell(col_w[3], row_h, severity,     border=1, align="C", fill=True)
        pdf.cell(col_w[4], row_h, comp_name,    border=1, align="L", fill=True)
        pdf.ln(row_h)
        fill = not fill
            # ---------- Note ----------
    pdf.ln(6)
    pdf.set_font("Arial", "I", 9)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(
        0,
        5,
        "Note: Confidence (%) reflects model prediction certainty for the detected anomaly. "
        "Associations map anomalies to the nearest turbine component identified during analysis."
    )


    # ---------- Footer ----------
    pdf.set_y(-20)
    pdf.set_font("Arial", "I", 8)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 5, active_model.footer_text(result.get("model_versions") or MODEL_VERSIONS), 0, 1, "C")  # US-GAN-08
    pdf.cell(0, 10, "Generated by Advanced Wind Turbine AI System © Accenture | Suzlon", 0, 0, "C")

    # Save file
    pdf.output(pdf_path)
    print(f"📄 PDF report created at: {pdf_path}")
# ------------------ Predict ------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    # US-GAN-05: reject synthetic images BEFORE saving, inference, drawing, PDF or any log write
    if inspection_guard.check_upload(data, file.filename):
        return JSONResponse(status_code=inspection_guard.HTTP_STATUS, content=inspection_guard.rejection_body())
    session_id = f"upload_{int(time.time())}"
    session_dir = os.path.join(OUTPUT_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    file_path = os.path.join(session_dir, file.filename)
    with open(file_path, "wb") as f:
        f.write(data)

    print(f"⚙️ Processing: {file.filename}")

    # Run inference
    # result = model.process_single_image(file_path, output_dir=session_dir, save_slices=False)
    # Run inference with lower confidence threshold (more sensitive detection)
    result = model.process_single_image(
    file_path,
    output_dir=session_dir,
    save_slices=False,
    components_conf=0.5,  # keep component detection steady
    anomaly_conf=0.40,    # lower this for more detections (try 0.10 or 0.05)
    iou_threshold=0.4,    # default, can tweak slightly if overlapping boxes appear
    association_threshold=0.1
    )

    result["session_id"] = session_id
    # US-GAN-08: every stored detection records the model version (and weights SHA-256) that produced it
    result["model_versions"] = MODEL_VERSIONS
    result["anomalies"] = active_model.stamp(result["anomalies"], MODEL_VERSIONS["anomaly"])
    result["components"] = active_model.stamp(result["components"], MODEL_VERSIONS["components"])

    # Annotated image output
    annotated_path = os.path.join(session_dir, f"{session_id}_annotated.jpg")
    model.draw_combined_results(file_path, result, annotated_path)

    # Generate PDF
    pdf_path = os.path.join(session_dir, f"{session_id}_report.pdf")
    create_pdf_report(result, annotated_path, pdf_path)

    # Relative paths for frontend
    rel_image_path = f"outputs_new/{session_id}/{os.path.basename(annotated_path)}"
    rel_pdf_path = f"outputs_new/{session_id}/{os.path.basename(pdf_path)}"

    result_entry = {
        "session_id": session_id,
        "summary": result["summary"],
        "components": result["components"],
        "anomalies": result["anomalies"],
        "model_versions": result["model_versions"],
        "associations": result["associations"],
        "output_paths": {
            "annotated_image_rel": rel_image_path.replace("\\", "/"),
            "pdf_report_rel": rel_pdf_path.replace("\\", "/"),
        },
    }

    # Save result
    results = load_json(RESULTS_FILE)
    results.append(result_entry)
    save_json(RESULTS_FILE, results)

    return result_entry

# ------------------ Bulk Predict ------------------
@app.post("/bulk_predict")
async def bulk_predict(files: List[UploadFile] = File(...)):
    # US-GAN-05: check EVERY upload before any is saved or processed; one synthetic file rejects the whole request
    contents = [await f.read() for f in files]
    rejected = [f.filename for f, data in zip(files, contents) if inspection_guard.check_upload(data, f.filename)]
    if rejected:
        return JSONResponse(status_code=inspection_guard.HTTP_STATUS,
                            content={**inspection_guard.rejection_body(), "rejected_files": rejected})
    total_files = len(files)
    PROGRESS_TRACKER["total"] = total_files
    PROGRESS_TRACKER["processed"] = 0
    PROGRESS_TRACKER["percentage"] = 0

    session_results = []

    print(f"🚀 Starting bulk processing for {total_files} files...")

    for index, (file, data) in enumerate(zip(files, contents), start=1):
        try:
            # Generate unique session ID
            timestamp = int(time.time())
            safe_filename = file.filename.replace(" ", "_")
            session_id = f"upload_{timestamp}_{safe_filename}"
            session_dir = os.path.join(OUTPUT_DIR, session_id)
            os.makedirs(session_dir, exist_ok=True)

            # Save uploaded file
            file_path = os.path.join(session_dir, file.filename)
            with open(file_path, "wb") as f:
                f.write(data)

            print(f"⚙️ Processing file {index}/{total_files}: {file.filename}")

            # Process the image using your model
            result = model.process_single_image(file_path, output_dir=session_dir, save_slices=False)
            result["session_id"] = session_id
            # US-GAN-08: model version (and weights SHA-256) on every stored detection
            result["model_versions"] = MODEL_VERSIONS
            result["anomalies"] = active_model.stamp(result["anomalies"], MODEL_VERSIONS["anomaly"])
            result["components"] = active_model.stamp(result["components"], MODEL_VERSIONS["components"])

            # Annotated output image
            annotated_path = os.path.join(session_dir, f"{session_id}_annotated.jpg")
            model.draw_combined_results(file_path, result, annotated_path)

            # Generate PDF
            pdf_path = os.path.join(session_dir, f"{session_id}_report.pdf")
            create_pdf_report(result, annotated_path, pdf_path)

            # Relative paths for frontend
            rel_image_path = f"outputs_new/{session_id}/{os.path.basename(annotated_path)}"
            rel_pdf_path = f"outputs_new/{session_id}/{os.path.basename(pdf_path)}"

            # Prepare JSON result entry
            result_entry = {
                "session_id": session_id,
                "summary": result["summary"],
                "components": result["components"],
                "anomalies": result["anomalies"],
        "model_versions": result["model_versions"],
                "associations": result["associations"],
                "output_paths": {
                    "annotated_image_rel": rel_image_path.replace("\\", "/"),
                    "pdf_report_rel": rel_pdf_path.replace("\\", "/"),
                },
            }

            # Append results to results_log.json
            results = load_json(RESULTS_FILE)
            results.append(result_entry)
            save_json(RESULTS_FILE, results)

            session_results.append(result_entry)

            # Update progress tracker
            PROGRESS_TRACKER["processed"] = index
            PROGRESS_TRACKER["percentage"] = round((index / total_files) * 100, 2)

            print(f"✅ Processed {index}/{total_files} ({PROGRESS_TRACKER['percentage']}%)")

            # Give async loop breathing room (useful for large batches)
            await asyncio.sleep(0.2)

        except Exception as e:
            print(f"❌ Error processing {file.filename}: {e}")
            continue

    PROGRESS_TRACKER["percentage"] = 100
    print("🎯 Bulk processing complete for all images.")

    return {"message": "Bulk processing complete", "results": session_results}


# ------------------ Get Progress ------------------
@app.get("/progress")
async def get_progress():
    """
    Returns real-time progress for bulk image processing.
    Used by Angular to update the animated progress bar.
    """
    return JSONResponse(content={
        "total": PROGRESS_TRACKER.get("total", 0),
        "processed": PROGRESS_TRACKER.get("processed", 0),
        "percentage": PROGRESS_TRACKER.get("percentage", 0)
    })


# ------------------ Get All Results ------------------
@app.get("/all_results")
async def all_results():
    # US-GAN-05: historical synthetic entries stay stored but are hidden from customers (file is not modified)
    # US-GAN-08: entries without a recorded model version are labelled UNRECORDED_LEGACY in the response only
    return active_model.with_legacy_marker(inspection_guard.customer_visible_results(load_json(RESULTS_FILE), OUTPUT_DIR))

# ------------------ Report Issue ------------------
@app.post("/report_issue")
async def report_issue(session_id: str = Form(...), reason: str = Form(...)):
    if inspection_guard.is_synthetic_session(OUTPUT_DIR, session_id):  # hidden synthetic session: never reportable
        return {"error": "Session not found"}
    results = load_json(RESULTS_FILE)
    reports = load_json(REPORT_FILE)

    item = next((r for r in results if r["session_id"] == session_id), None)
    if not item:
        return {"error": "Session not found"}

    item["reason"] = reason
    reports.append(item)
    results = [r for r in results if r["session_id"] != session_id]

    save_json(RESULTS_FILE, results)
    save_json(REPORT_FILE, reports)
    return {"message": f"Issue {session_id} reported successfully"}

# ------------------ Get Reported Issues ------------------
@app.get("/get_reports")
async def get_reports():
    return active_model.with_legacy_marker(inspection_guard.customer_visible_results(load_json(REPORT_FILE), OUTPUT_DIR))

# ------------------ Restore Issue ------------------
@app.post("/restore_issue")
async def restore_issue(session_id: str = Form(...)):
    results = load_json(RESULTS_FILE)
    reports = load_json(REPORT_FILE)

    item = next((r for r in reports if r["session_id"] == session_id), None)
    if not item:
        return {"error": "Session not found in reports"}

    item.pop("reason", None)
    results.append(item)
    reports = [r for r in reports if r["session_id"] != session_id]

    save_json(RESULTS_FILE, results)
    save_json(REPORT_FILE, reports)
    return {"message": f"Issue {session_id} restored successfully"}

# ------------------ Permanently Delete Issue ------------------
@app.post("/delete_issue")
async def delete_issue(session_id: str = Form(...)):
    reports = load_json(REPORT_FILE)
    before_count = len(reports)
    reports = [r for r in reports if r["session_id"] != session_id]
    after_count = len(reports)

    if before_count == after_count:
        return {"error": f"Session {session_id} not found in reported issues"}

    save_json(REPORT_FILE, reports)
    return {"message": f"Session {session_id} permanently deleted"}

# ------------------ Tag Supervisor ------------------
@app.post("/tag_supervisor")
async def tag_supervisor(session_id: str = Form(...), supervisor: str = Form(...), comment: str = Form(...)):
    if inspection_guard.is_synthetic_session(OUTPUT_DIR, session_id):
        return {"error": "Session not found"}
    supervisors = load_json(SUPERVISOR_FILE)
    entry = {
        "session_id": session_id,
        "supervisor": supervisor,
        "comment": comment,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    supervisors.append(entry)
    save_json(SUPERVISOR_FILE, supervisors)
    return {"message": f"Supervisor {supervisor} tagged for session {session_id}"}

@app.get("/get_supervisors")
async def get_supervisors():
    return inspection_guard.customer_visible_results(load_json(SUPERVISOR_FILE), OUTPUT_DIR)

# ------------------ Serve Files ------------------
@app.get("/outputs_new/{path:path}")
async def serve_output_files(path: str):
    normalized = path.replace("outputs_new/", "")
    # US-GAN-05: files of synthetic inspection sessions stay on disk but are never served
    if inspection_guard.output_path_is_synthetic(OUTPUT_DIR, normalized):
        return JSONResponse(status_code=404, content={"error": "File not found"})
    abs_path = os.path.join(OUTPUT_DIR, normalized)
    print(f"📁 Serving: {abs_path}")

    if os.path.exists(abs_path):
        return FileResponse(abs_path)
    return {"error": f"File not found at {abs_path}"}

# ------------------ Root ------------------
@app.get("/model_version")
def model_version():
    """US-GAN-08: the model versions loaded at startup (read-only; activation takes effect only after a service restart)."""
    return {"models": MODEL_VERSIONS, "activation_policy": ACTIVE_MODELS["_registry"]["activation_policy"],
            "registry": "production"}


@app.get("/")
def root():
    return {"message": "✅ Advanced Wind Defect Detection API Running"}

# ------------------ Run ------------------
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=5000, reload=True)