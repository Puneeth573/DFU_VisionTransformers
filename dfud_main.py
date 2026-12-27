"""DFU web app. Model: ConvNeXt-T (PyTorch) retrained on ulcer / no-ulcer patches and whole-foot photos
(weights: dfu_convnext_t_model/model.pt, code: benchmark/models.py). The previous TensorFlow EfficientNetB3 version
is kept as dfud_main_tf_efficientnetb3_backup.py.

Run from this folder:  conda activate VisionTransformer && PYTHONNOUSERSITE=1 python dfud_main.py
"""
from app import app
import os, sys
from flask import flash, request, redirect, url_for, render_template
from werkzeug.utils import secure_filename
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "benchmark"))
import models

ALLOWED_EXTENSIONS = set(['png', 'jpg', 'jpeg', 'gif'])
CLASS_NAMES = ["Abnormal (Ulcer)", "No ulcer"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.build("convnext_t", len(CLASS_NAMES))
model.load_state_dict(torch.load(os.path.join(HERE, "dfu_convnext_t_model", "model.pt"), map_location="cpu", weights_only=True))
model.to(device).eval()
print("Model loaded: ConvNeXt-T on", device, flush=True)


def predictor(img_path):
	"""Same preprocessing as training: RGB, resized to 224 x 224, values in [0, 1]."""
	img = Image.open(img_path).convert("RGB").resize((224, 224), Image.BILINEAR)
	x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
	with torch.no_grad():
		p = torch.softmax(model(x).float(), 1)[0].cpu().numpy()
	index = int(p.argmax())
	return CLASS_NAMES[index], float(p[index])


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
		img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
		file.save(img_path)
		print('upload_image filename: ' + filename)
		try:
			class_name, probability = predictor(img_path)
		except Exception as e:
			print('could not read image:', e)
			flash('The file could not be read as an image')
			return redirect(request.url)
		msg = f' image is of class {class_name} with a probability of {probability * 100: 6.2f} %'
		print(msg, flush=True)
		flash('Image successfully uploaded and prediction will be shown to right')
		return render_template('upload.html', filename=filename, pred_msg=msg)
	else:
		flash('Allowed image types are -> png, jpg, jpeg, gif')
		return redirect(request.url)

@app.route('/display/<filename>')
def display_image(filename):
	return redirect(url_for('static', filename='uploads/' + filename), code=301)

if __name__ == "__main__":
	app.run()
