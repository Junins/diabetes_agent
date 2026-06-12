import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import shap
from flask import Flask, request, jsonify
from sklearn.impute import SimpleImputer

app = Flask(__name__)

#carrega modelo e scaler
print("Carregando modelo e scaler...")
model = tf.keras.models.load_model('diabetes_model.h5')
scaler = joblib.load('scaler.save')
print("Modelo e scaler carregados com sucesso!")

#carrega os dados originais para criar o explainer
print("Carregando dados de background para o explainer...")
df = pd.read_csv('diabetes.csv')

#mesmo pré-processamento usado no treino
#substitui zeros por NaN e impute com mediana
cols_with_zero = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for col in cols_with_zero:
    df[col] = df[col].replace(0, np.nan)

#cria e aplica o imputer nos dados completos
imputer = SimpleImputer(strategy='median')
df[cols_with_zero] = imputer.fit_transform(df[cols_with_zero])

#seleciona as features e aplica o scaler
X_background = df.drop('Outcome', axis=1)
X_background_scaled = scaler.transform(X_background)

#usa uma amostra menor para o background
background_sample = X_background_scaled[:100]  #100 amostras

#cria o explainer
#GradientExplainer para redes neurais
print("Criando explainer SHAP (pode levar alguns segundos)...")
explainer = shap.GradientExplainer(model, background_sample)
print("Explainer pronto!")

#ordem esperada das features
FEATURES_ORDER = [
    'Pregnancies', 'Glucose', 'BloodPressure',
    'SkinThickness', 'Insulin', 'BMI',
    'DiabetesPedigreeFunction', 'Age'
]

@app.route('/explain', methods=['POST'])
def explain():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'Requisição sem corpo JSON'}), 400

    missing = [f for f in FEATURES_ORDER if f not in data]
    if missing:
        return jsonify({'error': f'Campos faltando: {missing}'}), 400

    try:
        #monta vetor de entrada
        input_vector = [data[feature] for feature in FEATURES_ORDER]
        input_array = np.array(input_vector).reshape(1, -1)

        #escalona
        input_scaled = scaler.transform(input_array)

        #calcula os valores SHAP
        #(shape: (1, n_features))
        shap_values = explainer.shap_values(input_scaled)
        #para classificação binária, shap_values é uma lista com um elemento
        shap_values = np.array(shap_values).squeeze()

        #predição
        prob = model.predict(input_scaled, verbose=0)[0][0]

        #cria dicionário com feature -> valor SHAP
        shap_dict = {feature: float(shap_values[i]) for i, feature in enumerate(FEATURES_ORDER)}

        #resposta
        response = {
            'probabilidade': float(prob),
            'shap_values': shap_dict,
            'interpretacao': "Valores positivos indicam contribuição para diabetes; negativos, contra."
        }
        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)