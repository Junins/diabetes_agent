import numpy as np
import joblib
import tensorflow as tf
from flask import Flask, request, jsonify

app = Flask(__name__)

#carrega modelo e scaler uma única vez
print("Carregando modelo e scaler...")
model = tf.keras.models.load_model('diabetes_model.h5')
scaler = joblib.load('scaler.save')
print("Modelo e scaler carregados com sucesso!")

#ordem esperada das features
FEATURES_ORDER = [
    'Pregnancies', 'Glucose', 'BloodPressure',
    'SkinThickness', 'Insulin', 'BMI',
    'DiabetesPedigreeFunction', 'Age'
]

@app.route('/predict', methods=['POST'])
def predict():
    #recebe json
    data = request.get_json()
    if not data:
        return jsonify({'error': 'Requisição sem corpo JSON'}), 400

    #verifica se todos os campos estão presentes
    missing = [f for f in FEATURES_ORDER if f not in data]
    if missing:
        return jsonify({'error': f'Campos faltando: {missing}'}), 400

    try:
        #monta vetor de entrada na ordem correta
        input_vector = [data[feature] for feature in FEATURES_ORDER]
        input_array = np.array(input_vector).reshape(1, -1)

        #escalona
        input_scaled = scaler.transform(input_array)

        #predição
        prob = model.predict(input_scaled, verbose=0)[0][0]
        pred_class = int(prob >= 0.5)

        #resposta
        response = {
            'probabilidade': float(prob),
            'classificacao': 'Diabético' if pred_class == 1 else 'Não diabético'
        }
        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    #roda o servidor flask
    app.run(host='0.0.0.0', port=5000, debug=True)