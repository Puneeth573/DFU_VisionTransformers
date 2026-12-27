import os
from app import app
import urllib.request
from flask import Flask, flash, request, redirect, url_for, render_template
from werkzeug.utils import secure_filename
from tensorflow import keras
import tensorflow as tf
import numpy as np
model=keras.models.load_model("./DFU") 
ALLOWED_EXTENSIONS = set(['png', 'jpg', 'jpeg', 'gif'])
class_names=["Abnormal", "Normal"]
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224 
TEST_PATH="./static/uploads"
 
# Load Test Dataset
def decode_img(img):
  # Convert the compressed string to a 3D uint8 tensor
  img = tf.io.decode_jpeg(img, channels=3)
  # Resize the image to the desired size
  return tf.image.resize(img, [IMAGE_HEIGHT, IMAGE_WIDTH])

def process_path(file_path):
  # Load the raw data from the file as a string
  img = tf.io.read_file(file_path)
  img = decode_img(img)
  return img


def predict(filename): 
	test_ds = tf.data.Dataset.list_files(str(TEST_PATH + '/' + filename), shuffle=False) 
	test_ds = test_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
	for images in test_ds.take(1): 
		prediction = np.argmax(model.predict(np.array([images])), axis = 1)
		images.numpy().astype("uint8")
		pred_msg=class_names[prediction[0]]
		print(class_names[prediction[0]])
		return class_names[prediction[0]]

def allowed_file(filename):
	return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
	
@app.route('/')
def upload_form():
	return render_template('upload.html')

@app.route('/', methods=['POST'])
def upload_image():
	if 'file' not in request.files:
		flash('No file part')
		return redirect(request.url)
	file = request.files['file']
	if file.filename == '':
		flash('No image selected for uploading')
		return redirect(request.url)
	if file and allowed_file(file.filename):
		filename = secure_filename(file.filename)
		file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
		
		print('upload_image filename: ' + filename)
		pred_msg=predict(filename)
		flash('Image successfully uploaded and prediction will be shown to right')
		return render_template('upload.html', filename=filename,pred_msg=pred_msg)
	else:
		flash('Allowed image types are -> png, jpg, jpeg')
		return redirect(request.url)

@app.route('/display/<filename>')
def display_image(filename): 
	return redirect(url_for('static', filename='uploads/' + filename), code=301)

if __name__ == "__main__":
	app.run()