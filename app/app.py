from flask import Flask, render_template, request, redirect
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Hide TensorFlow warnings (optional)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

from datetime import datetime

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = load_model("../model/hybrid_cnn_mlp.h5")

classes = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative"
}

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == "admin" and request.form["password"] == "admin":
            return redirect("/dashboard")
    return render_template("login.html")


# ---------------- REGISTER ----------------
@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        return redirect("/")   # after register go to login
    return render_template('register.html')


# ---------------- FORGOT PASSWORD ----------------
@app.route('/forgot', methods=['GET','POST'])
def forgot():
    if request.method == 'POST':
        return redirect("/")
    return render_template('forgot.html')


# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ---------------- PATIENT ----------------
@app.route('/patient')
def patient():
    return render_template('patient.html')


# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files.get("file")

    if not file:
        return "No file uploaded"

    patient_name = request.form.get("name")
    age = request.form.get("age")
    gender = request.form.get("gender")

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224,224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_class = np.argmax(prediction)
    confidence = float(np.max(prediction) * 100)

    label = classes[predicted_class]

    # Probabilities
    probs = prediction[0].tolist()

    top_predictions = sorted(
        [(classes[i], probs[i]*100) for i in range(len(probs))],
        key=lambda x: x[1],
        reverse=True
    )

    # Risk level
    if label == "No DR":
        risk = "Low Risk"
    elif label in ["Mild", "Moderate"]:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    # Suggestion
    if label == "No DR":
        suggestion = "Maintain healthy lifestyle and regular eye checkups."
    elif label == "Mild":
        suggestion = "Early stage with microaneurysms."
    elif label == "Moderate":
        suggestion = "Consult ophthalmologist within 3 months."
    elif label == "Severe":
        suggestion = "Immediate medical attention required."
    else:
        suggestion = "Urgent treatment needed to prevent vision loss."

    date = datetime.now().strftime("%d-%m-%Y %H:%M")

    # Save history safely
    with open("history.txt", "a") as f:
        f.write(f"{patient_name},{age},{gender},{label},{confidence},{date}\n")

    return render_template(
        "result.html",
        label=label,
        confidence=round(confidence,2),
        filename=file.filename,
        patient_name=patient_name,
        age=age,
        gender=gender,
        date=date,
        top_predictions=top_predictions,
        risk=risk,
        suggestion=suggestion
    )


# ---------------- HISTORY ----------------
@app.route("/history")
def history():
    records = []

    if os.path.exists("history.txt"):
        with open("history.txt", "r") as f:
            for line in f:
                try:
                    name, age, gender, label, conf, date = line.strip().split(",")
                    records.append({
                        "name": name,
                        "age": age,
                        "gender": gender,
                        "label": label,
                        "confidence": conf,
                        "date": date
                    })
                except:
                    continue

    return render_template("history.html", records=records)


# ---------------- CLEAR HISTORY ----------------
@app.route('/clear_history', methods=['POST'])
def clear_history():
    open("history.txt", "w").close()
    return redirect("/history")


# ---------------- GRAPHS ----------------
@app.route("/graphs")
def graphs():
    counts = {key: 0 for key in classes.values()}

    if os.path.exists("history.txt"):
        with open("history.txt", "r") as f:
            for line in f:
                try:
                    _, _, _, label, _, _ = line.strip().split(",")
                    if label in counts:
                        counts[label] += 1
                except:
                    continue

    return render_template("graphs.html", counts=counts)


# ---------------- DOWNLOAD REPORT ----------------
@app.route("/download/<filename>")
def download_report(filename):

    styles = getSampleStyleSheet()
    pdf_path = os.path.join(app.config["UPLOAD_FOLDER"], "report.pdf")

    doc = SimpleDocTemplate(pdf_path)
    content = []

    name = request.args.get('name')
    age = request.args.get('age')
    label = request.args.get('label')
    confidence = request.args.get('confidence')
    risk = request.args.get('risk')
    suggestion = request.args.get('suggestion')
    probs = request.args.get('probs')

    content.append(Paragraph("Diabetic Retinopathy Report", styles['Title']))
    content.append(Spacer(1, 12))

    content.append(Paragraph(f"<b>Name:</b> {name}", styles['Normal']))
    content.append(Paragraph(f"<b>Age:</b> {age}", styles['Normal']))
    content.append(Spacer(1, 12))

    content.append(Paragraph(f"<b>Prediction:</b> {label} ({confidence}%)", styles['Normal']))
    content.append(Paragraph(f"<b>Risk:</b> {risk}", styles['Normal']))
    content.append(Spacer(1, 12))

    content.append(Paragraph("<b>All Probabilities:</b>", styles['Heading3']))

    if probs:
        for line in probs.split("|"):
            if line.strip():
                content.append(Paragraph(line, styles['Normal']))

    content.append(Spacer(1, 12))
    content.append(Paragraph("<b>Medical Description:</b>", styles['Heading3']))
    content.append(Paragraph(suggestion, styles['Normal']))

    doc.build(content)

    return redirect("/static/uploads/report.pdf")


# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    return redirect("/")

@app.route("/about")
def about():
    return render_template("about.html")


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)