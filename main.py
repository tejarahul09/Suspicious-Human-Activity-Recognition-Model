from flask import Flask, render_template, Response, request
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from werkzeug.utils import secure_filename
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

app = Flask(__name__)
model = load_model('violence_cnn_model.h5')

UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Email credentials (replace with your values)
SENDER_EMAIL = 'balajir0907@gmail.com'
SENDER_PASSWORD = 'qfky oamc koaz axek'
RECEIVER_EMAIL = 'tejarahul186@gmail.com'

def send_email_alert():
    subject = "🚨 Violence Detected!"
    body = "Alert: A violent act was detected by the system."

    msg = MIMEMultipart()
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECEIVER_EMAIL
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        server.quit()
        print("✅ Email sent successfully")
    except Exception as e:
        print("❌ Failed to send email:", e)

def preprocess_frame(frame):
    frame = cv2.resize(frame, (64, 64))
    frame = frame / 255.0
    return np.expand_dims(frame, axis=0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return render_template('predict.html', error='No video file uploaded.')

    file = request.files['video']
    if file.filename == '':
        return render_template('predict.html', error='No file selected.')

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    cap = cv2.VideoCapture(filepath)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return render_template('predict.html', error='Could not extract frame from video.')

    processed = preprocess_frame(frame)
    prediction = model.predict(processed)[0]

    label = 'Violence' if np.argmax(prediction) == 1 else 'Non-Violence'
    score = float(prediction[1])  # Score for violence class

    if label == 'Violence':
        send_email_alert()

    return render_template('predict.html', label=label, violence_score=round(score, 2))

@app.route('/webcam')
def webcam():
    return render_template('webcam.html')

def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed = preprocess_frame(frame)
        prediction = model.predict(processed)[0]
        label = 'Non-Violence' if np.argmax(prediction) == 1 else 'Violence'

        if label == 'Violence':
            color = (0, 0, 255)
            send_email_alert()
        else:
            color = (0, 255, 0)

        text = f"{label} ({prediction[1]:.2f})"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/predict_webcam')
def predict_webcam():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)
