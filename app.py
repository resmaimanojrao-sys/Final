from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import uuid

app = Flask(__name__)
app.secret_key = 'abcd123'
users = {}

# Load model
model = load_model('MobileNetV2_deepfake_classification.h5')

# Class labels
class_names = ['Celeb-real', 'Celeb-synthesis']
label_mapping = {
    'Celeb-real': 'Detected Video is Real',
    'Celeb-synthesis': 'Detected Video is Fake'
}

# Upload settings
ALLOWED_EXTENSIONS = {'mp4'}
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# === Utility Functions ===
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_frames(video_path, num_frames=5):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(1, total_frames // num_frames)

    for i in range(0, total_frames, interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (224, 224))
        frame = frame / 255.0
        frames.append(frame)
        if len(frames) >= num_frames:
            break
    cap.release()
    return np.array(frames)

def predict_video(video_path):
    frames = extract_frames(video_path)
    if len(frames) == 0:
        return "No frames extracted", 0.0

    predictions = model.predict(frames)  # shape (num_frames, 2)
    avg_probs = np.mean(predictions, axis=0)
    predicted_class = np.argmax(avg_probs)
    confidence = avg_probs[predicted_class]

    class_label = class_names[predicted_class]
    return class_label, float(confidence)

# === Routes ===
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users:
            flash('Username already exists.', 'error')
            return redirect(url_for('signup'))
        users[username] = password
        flash('Signup successful!', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and users[username] == password:
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid credentials.', 'error')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash("Logged out.", "info")
    return redirect(url_for('login'))

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash("No file part in the request.", "error")
            return redirect(url_for('index'))

        file = request.files['file']
        if file.filename == '':
            flash("No file selected.", "error")
            return redirect(url_for('index'))

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4().hex}_{filename}"
            upload_path = os.path.join(UPLOAD_FOLDER, unique_filename)
            file.save(upload_path)

            # Convert video using FFmpeg to browser-compatible format
            converted_filename = unique_filename.replace(".mp4", "_converted.mp4")
            converted_path = os.path.join(UPLOAD_FOLDER, converted_filename)
            os.system(f'ffmpeg -i "{upload_path}" -vcodec libx264 -acodec aac -movflags +faststart "{converted_path}"')

            try:
                predicted_class, confidence = predict_video(upload_path)
                readable = label_mapping.get(predicted_class, predicted_class)

                return render_template(
                    'result.html',
                    disease=readable,
                    definition=f"Prediction confidence: {round(confidence * 100, 2)}%",
                    real_image_path=f'/static/uploads/{converted_filename}'
                )
            except Exception as e:
                flash(f"Prediction failed: {str(e)}", "error")
                return redirect(url_for('index'))
        else:
            flash("Invalid file type. Upload a .mp4 video.", "error")
            return redirect(url_for('index'))

    return render_template('index.html')

# Run app
if __name__ == '__main__':
    app.run(debug=True)
