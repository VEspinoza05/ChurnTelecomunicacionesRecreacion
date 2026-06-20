import numpy as np
import pandas as pd

# Configurar semilla para replicabilidad
np.random.seed(42)

# 1. Definir número de registros
n_samples = 10000

# 2. Generación de variables independientes independientes
senior_citizen = np.random.choice([0, 1], size=n_samples, p=[0.82, 0.18])
tenure = np.random.randint(1, 73, size=n_samples)  # De 1 a 72 meses
monthly_charges = np.round(
    np.random.uniform(19.0, 120.0, size=n_samples), 2
)  # Tarifas comunes en telecomunicaciones

# TotalCharges depende directamente de Tenure y MonthlyCharges con un ligero ruido
total_charges = np.round(
    tenure * monthly_charges * np.random.uniform(0.95, 1.05, size=n_samples), 2
)

internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.35, 0.45, 0.20]
)
tech_support = np.random.choice(["Sí", "No"], size=n_samples, p=[0.40, 0.60])
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"],
    size=n_samples,
    p=[0.55, 0.25, 0.20],
)
payment_method = np.random.choice(
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
    size=n_samples,
    p=[0.35, 0.25, 0.20, 0.20],
)

# NumComplaints modelada con distribución de Poisson (eventos raros: la mayoría tiene 0 o 1)
num_complaints = np.random.poisson(lam=0.8, size=n_samples)

# AvgDailyUsageHours promedio de horas de uso diario
avg_daily_usage_hours = np.round(
    np.random.normal(loc=5.5, scale=2.0, size=n_samples), 1
)
avg_daily_usage_hours = np.clip(
    avg_daily_usage_hours, 0, 24
)  # Limitar entre 0 y 24 horas

# 3. Creación del DataFrame base
df = pd.DataFrame(
    {
        "SeniorCitizen": senior_citizen,
        "Tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "InternetService": internet_service,
        "TechSupport": tech_support,
        "Contract": contract,
        "PaymentMethod": payment_method,
        "NumComplaints": num_complaints,
        "AvgDailyUsageHours": avg_daily_usage_hours,
    }
)

# 4. Inyección de Lógica de Negocio para la Variable Objetivo (Churn)
# Calculamos un "score de riesgo" basado en los atributos del cliente
risk_score = (
    (df["Contract"] == "Month-to-month").astype(int) * 2.0
    + (df["NumComplaints"] * 1.5)
    + (df["InternetService"] == "Fiber optic").astype(int) * 0.8
    + (df["PaymentMethod"] == "Electronic check").astype(int) * 0.5
    - (df["Tenure"] / 12) * 0.5  # A más meses, menos riesgo
    - (df["TechSupport"] == "Sí").astype(int) * 0.7
)

# Convertir el score de riesgo a una probabilidad mediante una función sigmoide
prob_churn = 1 / (1 + np.exp(-risk_score + 1.5))

# Generar la variable target (0 o 1) en base a la probabilidad calculada
df["Churn"] = np.random.binomial(1, prob_churn)

# 5. Guardar el archivo en formato CSV
df.to_csv("churn_telecom_sintetico.csv", index=False)

print(
    f"¡Dataset generado con éxito! Archivo guardado como 'churn_telecom_sintetico.csv'"
)
print(f"Distribución del Churn:\n{df['Churn'].value_counts(normalize=True)}")