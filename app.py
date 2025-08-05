from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import tensorflow as tf
import numpy as np
import os

app = Flask(__name__)

# Load the pre-trained model
model = load_model("food_cal.h5")

# Define class labels and their corresponding calorie values
labels = [
    "apple_pie", "baklava", "biriyani", "boiled_eggs", "bread", 
    "cake", "cheesecake", "chicken", "donuts", "falafel", 
    "fish", "hamburger", "Hot dog", "hummus", "ice_cream", 
    "lasagna", "macrons", "pancakes", "pizza", "Potato Fries", 
    "rice", "salad", "salmon", "sambosk", "shrimp", 
    "soup", "Spaghetti", "Steak", "suchi", "waffel"
]

calorie_estimates = {
    "apple_pie": 237, "baklava": 334, "biriyani": 290, "boiled_eggs": 68, "bread": 79, 
    "cake": 256, "cheesecake": 321, "chicken": 239, "donuts": 452, "falafel": 333, 
    "fish": 206, "hamburger": 354, "Hot dog": 289, "hummus": 177, "ice_cream": 207, 
    "lasagna": 135, "macrons": 250, "pancakes": 86, "pizza": 266, "Potato Fries": 312, 
    "rice": 206, "salad": 152, "salmon": 208, "sambosk": 215, "shrimp": 99, 
    "soup": 75, "Spaghetti": 221, "Steak": 271, "suchi": 143, "waffel": 291
}

ingredients = {
    "apple_pie": ["apples", "sugar", "flour", "butter", "cinnamon"],
    "baklava": ["phyllo dough", "nuts", "honey", "sugar", "butter"],
    "biriyani": ["rice", "chicken", "spices", "yogurt", "onions"],
    "boiled_eggs": ["eggs", "water", "salt"],
    "bread": ["flour", "water", "yeast", "salt"],
    "cake": ["flour", "sugar", "eggs", "butter", "baking powder"],
    "cheesecake": ["cream cheese", "sugar", "eggs", "graham crackers", "butter"],
    "chicken": ["chicken", "spices", "oil"],
    "donuts": ["flour", "sugar", "milk", "yeast", "oil"],
    "falafel": ["chickpeas", "parsley", "onions", "spices", "oil"],
    "fish": ["fish fillet", "lemon", "spices", "oil"],
    "hamburger": ["beef patty", "bun", "lettuce", "tomato", "cheese"],
    "Hot dog": ["sausage", "bun", "mustard", "ketchup"],
    "hummus": ["chickpeas", "tahini", "lemon juice", "garlic"],
    "ice_cream": ["milk", "cream", "sugar", "vanilla"],
    "lasagna": ["lasagna sheets", "cheese", "tomato sauce", "ground meat"],
    "macrons": ["almond flour", "powdered sugar", "egg whites"],
    "pancakes": ["flour", "milk", "eggs", "baking powder", "sugar"],
    "pizza": ["pizza dough", "tomato sauce", "cheese", "toppings"],
    "Potato Fries": ["potatoes", "oil", "salt"],
    "rice": ["rice", "water", "salt"],
    "salad": ["lettuce", "tomatoes", "cucumber", "olive oil"],
    "salmon": ["salmon fillet", "lemon", "spices"],
    "sambosk": ["flour", "meat", "spices", "oil"],
    "shrimp": ["shrimp", "garlic", "lemon", "butter"],
    "soup": ["broth", "vegetables", "spices"],
    "Spaghetti": ["spaghetti", "tomato sauce", "ground meat", "cheese"],
    "Steak": ["beef steak", "salt", "pepper"],
    "suchi": ["sushi rice", "seaweed", "fish", "soy sauce"],
    "waffel": ["flour", "milk", "eggs", "sugar", "butter"]
}

# Folder to save uploaded images
UPLOAD_FOLDER = 'static/upload'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def index():
    """Renders the homepage with an upload form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles image upload and prediction."""
    if 'file' not in request.files:
        return redirect(request.url)

    file = request.files['file']

    if file.filename == '':
        return redirect(request.url)

    if file:
        # Save the uploaded file
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        # Preprocess the image for prediction
        img = load_img(file_path, target_size=(224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

        # Predict the class
        prediction = model.predict(img_array)
        predicted_class = labels[np.argmax(prediction)]
        calorie_value = calorie_estimates.get(predicted_class, "Unknown")
        ingredient_list = ingredients.get(predicted_class, ["Unknown"])

        # Pass the prediction and uploaded image to the result page
        return render_template(
            'result.html',
            label=predicted_class,
            calorie=calorie_value,
            ingredients=ingredient_list,
            image_path=file.filename
        )

if __name__ == "__main__":
    # Ensure the upload folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    app.run(debug=True)
