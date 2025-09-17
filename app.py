from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
app = Flask(__name__)
# Load your trained model
model = tf.keras.models.load_model("tumor_model.h5")

# Define class labels
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']  # receive image file
    img = image.load_img(file, target_size=(150, 150))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array)
    predicted_class = classes[np.argmax(prediction)]
    
    return jsonify({'prediction': predicted_class})

if __name__ == "__main__":
    app.run()
