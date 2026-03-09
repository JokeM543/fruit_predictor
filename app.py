import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Fruit & Vegetable Classifier", page_icon="🍎")

CLASS_NAMES = [
    "apple", "banana", "beetroot", "bell pepper", "cabbage", "capsicum",
    "carrot", "cauliflower", "chilli pepper", "corn", "cucumber",
    "eggplant", "garlic", "ginger", "grapes", "jalepeno", "kiwi",
    "lemon", "lettuce", "mango", "onion", "orange", "paprika", "pear",
    "peas", "pineapple", "pomegranate", "potato", "raddish",
    "soy beans", "spinach", "sweetcorn", "sweetpotato", "tomato",
    "turnip", "watermelon"
]

IMG_SIZE = (224, 224)
MODEL_PATH = "best_fruit_veg_finetuned.keras"


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def prepare_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    arr = np.array(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict_image(model, image: Image.Image):
    img_batch = prepare_image(image)

    # Do NOT preprocess manually here because preprocessing is already inside your model
    pred = model.predict(img_batch, verbose=0)[0]

    top_indices = np.argsort(pred)[::-1][:5]
    predicted_index = int(top_indices[0])

    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(pred[predicted_index])
    top5 = [(CLASS_NAMES[i], float(pred[i])) for i in top_indices]

    return predicted_class, confidence, top5


st.title("Fruit & Vegetable Classifier")
st.write("Upload a photo and I’ll predict what fruit or vegetable it is.")

model = load_model()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "bmp", "gif", "webp"]
)

camera_file = st.camera_input("Or take a picture")

image_source = camera_file if camera_file is not None else uploaded_file

if image_source is not None:
    image = Image.open(image_source)
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Predicting..."):
        predicted_class, confidence, top5 = predict_image(model, image)

    st.subheader(f"Prediction: {predicted_class}")
    st.write(f"Confidence: {confidence:.2%}")

    st.subheader("Top 5 predictions")
    for name, score in top5:
        st.write(f"{name}: {score:.2%}")