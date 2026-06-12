from flask import Flask, request, render_template, jsonify
import requests
import json

app = Flask(__name__)

#url dos agentes internos
PREDICTOR_URL = "http://localhost:5000/predict"
EXPLAINER_URL = "http://localhost:5001/explain"

@app.route('/')
def index():
#enderiza o formulário html
    return render_template('form.html')

@app.route('/predict', methods=['POST'])
def predict():
#Recebe os dados do formulário
#chama os agentes e retorna o resultado
    try:
        #coleta os dados do formulário
        patient_data = {
            'Pregnancies': float(request.form['Pregnancies']),
            'Glucose': float(request.form['Glucose']),
            'BloodPressure': float(request.form['BloodPressure']),
            'SkinThickness': float(request.form['SkinThickness']),
            'Insulin': float(request.form['Insulin']),
            'BMI': float(request.form['BMI']),
            'DiabetesPedigreeFunction': float(request.form['DiabetesPedigreeFunction']),
            'Age': float(request.form['Age'])
        }
    except KeyError as e:
        return jsonify({'error': f'Campo ausente: {e}'}), 400
    except ValueError:
        return jsonify({'error': 'Valores numéricos inválidos'}), 400

    #chama o agente preditivo
    try:
        pred_response = requests.post(PREDICTOR_URL, json=patient_data, timeout=5)
        pred_response.raise_for_status()
        pred_result = pred_response.json()
    except requests.exceptions.RequestException as e:
        return jsonify({'error': f'Erro ao consultar agente preditivo: {str(e)}'}), 500

    #chama o agente explicador
    try:
        expl_response = requests.post(EXPLAINER_URL, json=patient_data, timeout=10)
        expl_response.raise_for_status()
        expl_result = expl_response.json()
    except requests.exceptions.RequestException as e:
        return jsonify({'error': f'Erro ao consultar agente explicador: {str(e)}'}), 500

    #combina os resultados
    result = {
        'probabilidade': pred_result.get('probabilidade'),
        'classificacao': pred_result.get('classificacao'),
        'shap_values': expl_result.get('shap_values'),
        'interpretacao': expl_result.get('interpretacao', '')
    }
    return jsonify(result)

if __name__ == '__main__':
    #executa o orquestrador na porta 8080
    app.run(host='0.0.0.0', port=8080, debug=True)