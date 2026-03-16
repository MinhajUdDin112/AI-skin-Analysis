import os
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")
app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg", "gif"}
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]
app.secret_key = "your_secret_key"  # Replace with your secret key

# Ensure the upload folder exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Load the pre-trained models once at startup
# Make sure these files exist in the 'models' folder
cnn_model = load_model(os.path.join("models", "cnn_model.keras"))
densenet_model = load_model(os.path.join("models", "densenet_model.keras"))
efficientnet_model = load_model(os.path.join("models", "efficientnet_model.keras"))
# Categories of skin conditions
categories = ['acne', 'dark spots', 'normal skin', 'puffy eyes', 'wrinkles']

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]

# Function to predict the skin condition
def predict_skin_condition(model_type, img_path):
    # Select the model
    if model_type == 'cnn':
        model = cnn_model
    elif model_type == 'densenet':
        model = densenet_model
    elif model_type == 'efficientnet':
        model = efficientnet_model
    else:
        raise ValueError("Invalid model type. Choose 'cnn', 'densenet', or 'efficientnet'.")

    # Preprocess the image
    img = cv2.imread(img_path)
    img = cv2.resize(img, (128, 128))
    img = np.expand_dims(img, axis=0) / 255.0

    # Perform prediction
    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    return categories[class_index]

# Return probabilities for all categories
def predict_skin_probabilities(model_type, img_path):
    if model_type == 'cnn':
        model = cnn_model
    elif model_type == 'densenet':
        model = densenet_model
    elif model_type == 'efficientnet':
        model = efficientnet_model
    else:
        raise ValueError("Invalid model type. Choose 'cnn', 'densenet', or 'efficientnet'.")

    img = cv2.imread(img_path)
    img = cv2.resize(img, (128, 128))
    img = np.expand_dims(img, axis=0) / 255.0

    prediction = model.predict(img)
    probs = prediction[0].tolist()
    return dict(zip(categories, probs))
# Treatment suggestions
def suggest_treatment(condition):
    treatments = {
        'acne': [
            "Use a salicylic acid-based cleanser twice a day.",
            "Apply a benzoyl peroxide cream to affected areas.",
            "Moisturize with a non-comedogenic, oil-free lotion.",
            "Always wear sunscreen (SPF 30+) during the day."
        ],
        'dark spots': [
            "Use a gentle exfoliating cleanser with glycolic acid.",
            "Apply a Vitamin C serum daily to brighten skin tone.",
            "Protect your skin with a broad-spectrum sunscreen.",
            "Consider professional treatments like chemical peels."
        ],
        'normal skin': [
            "Cleanse with a gentle hydrating cleanser twice a day.",
            "Use a lightweight moisturizer with hyaluronic acid.",
            "Apply sunscreen with at least SPF 30 in the morning.",
            "Maintain a healthy diet and stay hydrated."
        ],
        'puffy eyes': [
            "Apply a cold compress for a few minutes in the morning.",
            "Use an under-eye cream with caffeine or retinol.",
            "Avoid excess salt and stay hydrated throughout the day.",
            "Sleep with your head slightly elevated."
        ],
        'wrinkles': [
            "Cleanse with a mild, hydrating cleanser.",
            "Apply a retinol-based serum at night.",
            "Use a peptide-rich moisturizer to boost skin elasticity.",
            "Always wear sunscreen to prevent further aging."
        ],
    }
    return treatments.get(condition, ["Consult a dermatologist for personalized advice."])

# Determine inflammation level based on condition
def get_inflammation_level(condition, confidence):
    if condition == 'normal skin':
        return 'low'
    elif condition in ['acne', 'puffy eyes']:
        if confidence > 0.7:
            return 'high'
        elif confidence > 0.5:
            return 'normal'
        else:
            return 'low'
    elif condition == 'dark spots':
        return 'normal'
    elif condition == 'wrinkles':
        return 'low'
    else:
        return 'normal'

# Landing page (index.html)
@app.route('/')
def index():
    return render_template("index.html")

# Upload page (upload.html)

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == "POST":
        if 'file' not in request.files:
            flash("No file part in the request.")
            print("DEBUG: No file part in request")
            return redirect(request.url)

        file = request.files['file']

        if file.filename == "":
            flash("No file selected.")
            print("DEBUG: No file selected")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(file_path)
            print(f"DEBUG: File saved at {file_path}")

            try:
                condition = predict_skin_condition('densenet', file_path)
                treatment = suggest_treatment(condition)
                print(f"DEBUG: Predicted condition - {condition}")
            except Exception as e:
                flash(f"Error processing image: {str(e)}")
                print(f"DEBUG: Error processing image - {str(e)}")
                return redirect(request.url)

            return render_template("results.html",
                                   image_path=url_for('static', filename=f"uploads/{filename}"),
                                   condition=condition,
                                   treatment=treatment)
        else:
            flash("Invalid file type. Please upload an image file.")
            print("DEBUG: Invalid file type")
            return redirect(request.url)

    return render_template("upload.html")

# API: return JSON with probabilities for all categories
@app.route('/api/predict', methods=['POST'])
def api_predict():
    if 'file' not in request.files:
        return {"error": "No file part in the request."}, 400

    file = request.files['file']
    if file.filename == "":
        return {"error": "No file selected."}, 400

    if not (file and allowed_file(file.filename)):
        return {"error": "Invalid file type. Please upload an image file."}, 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    try:
        model_type = request.form.get("model", "densenet")
        probs = predict_skin_probabilities(model_type, file_path)
        sorted_probs = sorted(
            [{"label": k, "probability": float(v)} for k, v in probs.items()],
            key=lambda x: x["probability"],
            reverse=True
        )

         # delete file after prediction
        if os.path.exists(file_path):
            os.remove(file_path)

        top_prediction = sorted_probs[0] if sorted_probs else None
        inflammation = get_inflammation_level(top_prediction["label"], top_prediction["probability"]) if top_prediction else None
        return {
            "model": model_type,
            "predictions": sorted_probs,
            "top_label": top_prediction["label"] if top_prediction else None,
            "confidence": round(top_prediction["probability"] * 100, 2) if top_prediction else None,
            "inflammation": inflammation
        }
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        
        return {"error": f"Error processing image: {str(e)}"}, 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)  # 0.0.0.0 allows external access
