from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.applications.resnet50 import decode_predictions
from tensorflow.keras.preprocessing import image
from google.colab import files
import numpy as np

print("Upload an image")

# Upload image
uploaded = files.upload()

# Get uploaded file name
img_path = list(uploaded.keys())[0]

# Load ResNet50 model
model = ResNet50(weights='imagenet')

# Load and process image
img = image.load_img(img_path, target_size=(224, 224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)

# Predict object
preds = model.predict(x)

# Get top prediction
label = decode_predictions(preds, top=1)[0][0][1]

# Generate caption
caption = "A picture of a " + label + "."

print("\nGenerated Caption:")
print(caption)
