from flask import Flask, request, render_template
import base64
import numpy as np
import pickle
import re
import tensorflow as tf
from tensorflow.keras.models import load_model
from cryptography.fernet import Fernet

# Flask setup
app = Flask(__name__)

# Encryption setup
ENCRYPTION_KEY = Fernet.generate_key()
cipher = Fernet(ENCRYPTION_KEY)

# Define the same AttentionLayer used during training
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K

class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='att_weight', shape=(input_shape[-1], 1),
                                 initializer='random_normal', trainable=True)
        self.b = self.add_weight(name='att_bias', shape=(input_shape[1], 1),
                                 initializer='zeros', trainable=True)
        super(AttentionLayer, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1)

# Load model and helpers
model = load_model("bilstm_attention_model.h5", custom_objects={'AttentionLayer': AttentionLayer})
with open("tknizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)


# Constants
MAX_LEN = 500

# Utility functions
def clean_code(text):
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def encrypt_text(text):
    try:
        encrypted_text = cipher.encrypt(text.encode())
        return base64.urlsafe_b64encode(encrypted_text).decode()
    except Exception as e:
        return f"Encryption Error: {str(e)}"

def decrypt_text(encrypted_text):
    try:
        decoded = base64.urlsafe_b64decode(encrypted_text)
        decrypted = cipher.decrypt(decoded).decode()
        return decrypted
    except Exception as e:
        return f"Decryption Error: {str(e)}"

def preprocess_text(code_text):
    code_text = clean_code(code_text)
    seq = tokenizer.texts_to_sequences([code_text])
    padded = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=MAX_LEN, padding='post')
    return padded

@app.route("/")
def home():
    return render_template("index.html", prediction="")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        code_input = request.form["code"]
        encrypted_code = encrypt_text(code_input)
        if "Error" in encrypted_code:
            raise ValueError("Encryption failed!")

        decrypted_code = decrypt_text(encrypted_code)
        if "Error" in decrypted_code:
            raise ValueError("Decryption failed!")

        processed = preprocess_text(decrypted_code)
        prediction = model.predict(processed)
        pred_label = label_encoder.inverse_transform([np.argmax(prediction)])[0]

        return render_template("index.html", prediction=pred_label)

    except Exception as e:
        return render_template("index.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True)
