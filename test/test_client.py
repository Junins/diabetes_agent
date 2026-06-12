import requests
import json

# Dados de um paciente (exemplo)
paciente = {
    'Pregnancies': 2,
    'Glucose': 130,
    'BloodPressure': 80,
    'SkinThickness': 25,
    'Insulin': 80,
    'BMI': 32.5,
    'DiabetesPedigreeFunction': 0.5,
    'Age': 35
}

url = 'http://localhost:5000/predict'

response = requests.post(url, json=paciente)

if response.status_code == 200:
    resultado = response.json()
    print(f"Resposta do agente:\n{json.dumps(resultado, indent=2)}")
else:
    print(f"Erro {response.status_code}: {response.text}")