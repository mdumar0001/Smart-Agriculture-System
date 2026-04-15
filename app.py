from flask import Flask, request, render_template
import numpy as np
import pickle
import os

app = Flask(__name__)

# ===== SAFE PATH =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ===== LOAD MODELS =====
crop_model = pickle.load(open(os.path.join(BASE_DIR, 'model.pkl'), 'rb'))
sc = pickle.load(open(os.path.join(BASE_DIR, 'standscaler.pkl'), 'rb'))
ms = pickle.load(open(os.path.join(BASE_DIR, 'minmaxscaler.pkl'), 'rb'))
yield_model = pickle.load(open(os.path.join(BASE_DIR, 'yield_model.pkl'), 'rb'))

# ===== ROUTES =====

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/contact')
def contact():
    return render_template("contact.html")

# ===== CROP PREDICTION =====
@app.route("/predict_crop", methods=['POST'])
def predict_crop():
    try:
        N = float(request.form['Nitrogen'])
        P = float(request.form['Phosporus'])
        K = float(request.form['Potassium'])
        temp = float(request.form['Temperature'])
        humidity = float(request.form['Humidity'])
        ph = float(request.form['Ph'])
        rainfall = float(request.form['Rainfall'])

        features = [N, P, K, temp, humidity, ph, rainfall]
        features = np.array(features).reshape(1, -1)

        scaled = ms.transform(features)
        final = sc.transform(scaled)

        prediction = crop_model.predict(final)

        crop_dict = {
            1:"Rice",2:"Maize",3:"Jute",4:"Cotton",5:"Coconut",
            6:"Papaya",7:"Orange",8:"Apple",9:"Muskmelon",
            10:"Watermelon",11:"Grapes",12:"Mango",13:"Banana",
            14:"Pomegranate",15:"Lentil",16:"Blackgram",
            17:"Mungbean",18:"Mothbeans",19:"Pigeonpeas",
            20:"Kidneybeans",21:"Chickpea",22:"Coffee"
        }

        crop = crop_dict.get(prediction[0], "Unknown")

        return render_template("index.html", crop_result=crop)

    except Exception as e:
        return render_template("index.html", crop_result="Error occurred")

# ===== YIELD PREDICTION =====
@app.route("/predict_yield", methods=['POST'])
def predict_yield():
    try:
        N = float(request.form['Nitrogen'])
        P = float(request.form['Phosporus'])
        K = float(request.form['Potassium'])
        temp = float(request.form['Temperature'])
        rainfall = float(request.form['Rainfall'])

        features = [[N, P, K, temp, rainfall]]

        prediction = yield_model.predict(features)

        return render_template("index.html", yield_result=round(prediction[0], 2))

    except Exception as e:
        return render_template("index.html", yield_result="Error occurred")

# ===== RUN =====
if __name__ == "__main__":
    app.run()