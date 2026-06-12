import requests
import json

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

url = 'http://localhost:5001/explain'
response = requests.post(url, json=paciente)

if response.status_code == 200:
    resultado = response.json()
    print("Explicação SHAP:")
    print(f"Probabilidade: {resultado['probabilidade']:.4f}")
    print("\nContribuição de cada feature:")
    for feat, val in resultado['shap_values'].items():
        print(f"  {feat:25s}: {val:+.4f}")
    print("\n" + resultado['interpretacao'])
else:
    print(f"Erro {response.status_code}: {response.text}")