from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = load_model("synthetic_breast_cancer_model.h5")

# Image parameters
IMG_SIZE = (128, 128)

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded!", 400
    file = request.files['file']
    if file.filename == '':
        return "No selected file", 400

    # Save and preprocess image
    filepath = os.path.join('static', file.filename)
    file.save(filepath)
    
    img = image.load_img(filepath, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    pred = model.predict(img_array)[0][0]
    label = "Malignant" if pred > 0.5 else "Benign"

    return render_template('index.html', prediction=label, image_path=filepath)

# Run app
if __name__ == '__main__':
    app.run(debug=True)
