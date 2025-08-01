from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# 🔹 Load vectorizer and 4 trait models
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('model_IE.pkl', 'rb') as f:
    model_IE = pickle.load(f)

with open('model_NS.pkl', 'rb') as f:
    model_NS = pickle.load(f)

with open('model_FT.pkl', 'rb') as f:
    model_FT = pickle.load(f)

with open('model_JP.pkl', 'rb') as f:
    model_JP = pickle.load(f)

# 🔹 Convert binary prediction to MBTI short type
def translate_back(personality):
    b_Pers_list = [['I', 'E'], ['N', 'S'], ['F', 'T'], ['P', 'J']]
    return ''.join(b_Pers_list[i][val] for i, val in enumerate(personality))

# 🔹 MBTI full-form mapping
mbti_full_form = {
    'I': 'Introversion',
    'E': 'Extraversion',
    'N': 'Intuition',
    'S': 'Sensing',
    'F': 'Feeling',
    'T': 'Thinking',
    'J': 'Judging',
    'P': 'Perceiving'
}

def get_full_description(mbti_type):
    return ', '.join([mbti_full_form[c] for c in mbti_type])

# 🔹 Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        user_text = request.form['user_text']
        vector_input = vectorizer.transform([user_text])

        # Predict each of the 4 traits
        prediction = [
            int(model_IE.predict(vector_input)[0]),
            int(model_NS.predict(vector_input)[0]),
            int(model_FT.predict(vector_input)[0]),
            int(model_JP.predict(vector_input)[0])
        ]

        personality = translate_back(prediction)
        full_description = get_full_description(personality)

        return render_template(
            'index.html',
            prediction_text=f"Predicted Personality Type: {personality}",
            full_form_text=f"({full_description})"
        )

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
