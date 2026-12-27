from app import app
import os 
import urllib.request
from flask import Flask, flash, request, redirect, url_for, render_template
from werkzeug.utils import secure_filename
from tensorflow import keras
import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow.keras.models import Model, load_model, Sequential
import cv2 as cv2
import shutil
ALLOWED_EXTENSIONS = set(['png', 'jpg', 'jpeg', 'gif'])
working_dir = r'./modelh5'
csv_path="./modelh5/class_dict.csv" # path to class_dict.csv
model_path="./modelh5/EfficientNetB3-ulcers-100.0.h5"# path to the trained model
model=load_model(model_path)
class_df=pd.read_csv(csv_path)  
def predictor(sdir,crop_image = False):    
	# read in the csv file 
	img_height=int(class_df['height'].iloc[0])
	img_width =int(class_df['width'].iloc[0])
	img_size=(img_width, img_height)
	scale=class_df['scale by'].iloc[0] 
	try: 
		s=int(scale)
		s2=1
		s1=0
	except:
		split=scale.split('-')
		s1=float(split[1])
		s2=float(split[0].split('*')[1]) 
		print (s1,s2)
	path_list=[]
	paths=os.listdir(sdir)
	for f in paths:
		path_list.append(os.path.join(sdir,f))
	print ('Model is being loaded- this will take about 10 seconds')
	image_count=len(path_list)    
	index_list=[] 
	prob_list=[]
	cropped_image_list=[]
	good_image_count=0
	for i in range (image_count):       
		img=cv2.imread(path_list[i])
		if crop_image == True:
			status, img=crop(img)
		else:
			status=True
		if status== True:
			good_image_count +=1
			img=cv2.resize(img, img_size)            
			cropped_image_list.append(img)
			img=img*s2 - s1
			img=np.expand_dims(img, axis=0)
			p= np.squeeze (model.predict(img))           
			index=np.argmax(p)            
			prob=p[index]
			index_list.append(index)
			prob_list.append(prob)
	if good_image_count==1:
		class_name= class_df['class'].iloc[index_list[0]]
		probability= prob_list[0]
		img=cropped_image_list [0] 
		# plt.title(class_name, color='blue', fontsize=16)
		# plt.axis('off')
		# plt.imshow(img)
		return class_name, probability
	elif good_image_count == 0:
		return None, None
	most=0
	for i in range (len(index_list)-1):
		key= index_list[i]
		keycount=0
		for j in range (i+1, len(index_list)):
			nkey= index_list[j]            
			if nkey == key:
				keycount +=1                
		if keycount> most:
			most=keycount
			isave=i             
	best_index=index_list[isave]    
	psum=0
	bestsum=0
	for i in range (len(index_list)):
		psum += prob_list[i]
		if index_list[i]==best_index:
			bestsum += prob_list[i]  
	img= cropped_image_list[isave]/255    
	class_name=class_df['class'].iloc[best_index]
	# plt.title(class_name, color='blue', fontsize=16)
	# plt.axis('off')
	# plt.imshow(img)
	return class_name, bestsum/image_count
def print_in_color(txt_msg,fore_tupple,back_tupple,):
	#prints the text_msg in the foreground color specified by fore_tupple with the background specified by back_tupple 
	#text_msg is the text, fore_tupple is foregroud color tupple (r,g,b), back_tupple is background tupple (r,g,b)
	rf,gf,bf=fore_tupple
	rb,gb,bb=back_tupple
	msg='{0}' + txt_msg
	mat='\33[38;2;' + str(rf) +';' + str(gf) + ';' + str(bf) + ';48;2;' + str(rb) + ';' +str(gb) + ';' + str(bb) +'m' 
	print(msg .format(mat), flush=True)
	print('\33[0m', flush=True) # returns default print color to back to black
	return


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
		store_path=os.path.join(working_dir, 'storage')
		if os.path.isdir(store_path):
			shutil.rmtree(store_path)
		os.mkdir(store_path)
		# input an image of an ulcer
		img_path=r'./static/uploads/'+filename
		img=cv2.imread(img_path,  cv2.IMREAD_REDUCED_COLOR_2)
		img=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		# model was trained on rgb images so convert image to rgb
		file_name=os.path.split(img_path)[1]
		dst_path=os.path.join(store_path, file_name)
		cv2.imwrite(dst_path, img)
		# check if the directory was created and image stored
		print (os.listdir(store_path))
		
		class_name, probability=predictor(store_path, crop_image = False) # run the classifier
		msg=f' image is of class {class_name} with a probability of {probability * 100: 6.2f} %'
		print_in_color(msg, (0,255,255), (65,85,55))
		
		flash('Image successfully uploaded and prediction will be shown to right')
		return render_template('upload.html', filename=filename,pred_msg=msg)
	else:
		flash('Allowed image types are -> png, jpg, jpeg')
		return redirect(request.url)

@app.route('/display/<filename>')
def display_image(filename): 
	return redirect(url_for('static', filename='uploads/' + filename), code=301)

if __name__ == "__main__":
	app.run()