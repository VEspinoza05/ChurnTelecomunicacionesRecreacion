import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

# 1. Cargar el dataset
df = pd.read_csv("churn_telecom_sintetico.csv")
X = df.drop(columns=["Churn"])
y = df["Churn"]

# --- Analisis exploratorio de datos antes de aplicar el entrenamiento ---

# Mapear el target para que las leyendas de los gráficos sean más claras
df["Churn_Label"] = df["Churn"].map({0: "Se queda", 1: "Churn"})

# Configurar el lienzo de visualización
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# --- GRÁFICO 1: Proporción de Churn por Tipo de Contrato ---
contract_churn = pd.crosstab(
    df["Contract"], df["Churn_Label"], normalize="index"
)
contract_churn.plot(kind="bar", stacked=True, ax=axes[0], color=["#2b5c8f", "#d95f02"])
axes[0].set_title("Proporción de Churn por Tipo de Contrato", fontsize=13)
axes[0].set_xlabel("Tipo de Contrato")
axes[0].set_ylabel("Proporción (1.0 = 100%)")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)

# --- GRÁFICO 2: Distribución de la Antigüedad (Tenure) ---
sns.kdeplot(
    data=df,
    x="Tenure",
    hue="Churn_Label",
    fill=True,
    common_norm=False,
    palette=["#2b5c8f", "#d95f02"],
    alpha=0.5,
    linewidth=2,
    ax=axes[1],
)
axes[1].set_title("Distribución de Antigüedad (Tenure) por Churn", fontsize=13)
axes[1].set_xlabel("Meses de Antigüedad")
axes[1].set_ylabel("Densidad")

# --- GRÁFICO 3: Boxplot de Quejas de Clientes ---
sns.boxplot(
    data=df,
    x="Churn_Label",
    y="NumComplaints",
    palette=["#2b5c8f", "#d95f02"],
    ax=axes[2],
)
axes[2].set_title("Número de Quejas registradas por Estado", fontsize=13)
axes[2].set_xlabel("Estado del Cliente")
axes[2].set_ylabel("Número de Quejas")

# Ajustar espaciado y mostrar
plt.tight_layout()
plt.show()

# 2. Dividir en entrenamiento y prueba ANTES de aplicar SMOTE
# (SMOTE solo se aplica en el conjunto de entrenamiento para evitar data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Definir las columnas por tipo para el ColumnTransformer
numeric_features = ["MonthlyCharges", "TotalCharges", "Tenure", "AvgDailyUsageHours"]
categorical_features = [
    "InternetService",
    "TechSupport",
    "Contract",
    "PaymentMethod",
]
passthrough_features = ["SeniorCitizen", "NumComplaints"]

# 4. Crear el Preprocesador (ColumnTransformer)
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numeric_features,
        ),  # Estandariza a media 0 y varianza 1
        (
            "cat",
            OneHotEncoder(drop="first", sparse_output=False),
            categorical_features,
        ),  # One-Hot encoding
    ],
    remainder="passthrough",  # Deja intactas las columnas que no necesitan cambios
)

# 5. Crear el Pipeline usando imblearn (soporta SMOTE + Modelos)
# El Pipeline de imblearn asegura que SMOTE solo transforme el set de entrenamiento durante el fit
pipeline = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "smote",
            SMOTE(random_state=42),
        ),  # Balancea las clases en el set de entrenamiento
        (
            "model",
            XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
                eval_metric="logloss",
            ),
        ),
    ]
)

# 6. Entrenar todo el flujo
pipeline.fit(X_train, y_train)

# 7. Evaluar el modelo
y_pred = pipeline.predict(X_test)

print("=== REPORTE DE CLASIFICACIÓN (CON SMOTE Y ESCALAMIENTO) ===")
print(classification_report(y_test, y_pred))

print("=== MATRIZ DE CONFUSIÓN ===")
print(confusion_matrix(y_test, y_pred))

# --- Graficacion ---

# 1. Obtener las predicciones y probabilidades del pipeline entrenado
y_pred = pipeline.predict(X_test)
# Probabilidades de la clase positiva (Churn = 1)
y_probs = pipeline.predict_proba(X_test)[:, 1]

# 2. Configurar el lienzo de matplotlib (1 fila, 3 columnas)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# --- GRÁFICO 1: Matriz de Confusión ---
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=axes[0],
    cbar=False,
    annot_kws={"size": 14},
)
axes[0].set_title("Matriz de Confusión", fontsize=14, pad=10)
axes[0].set_xlabel("Predicción del Modelo", fontsize=12)
axes[0].set_ylabel("Clase Real (True)", fontsize=12)
axes[0].set_xticklabels(["No Churn", "Churn"])
axes[0].set_yticklabels(["No Churn", "Churn"])

# --- GRÁFICO 2: Curva AUC-ROC ---
RocCurveDisplay.from_predictions(
    y_test, y_probs, ax=axes[1]
)
axes[1].plot(
    [0, 1], [0, 1], color="navy", linestyle="--"
)  # Línea de referencia aleatoria
axes[1].set_title("Curva AUC-ROC", fontsize=14, pad=10)
axes[1].set_xlabel("Tasa de Falsos Positivos (FPR)", fontsize=12)
axes[1].set_ylabel("Tasa de Verdaderos Positivos (TPR)", fontsize=12)
axes[1].grid(True, linestyle=":", alpha=0.6)

# --- GRÁFICO 3: Curva Precision-Recall ---
PrecisionRecallDisplay.from_predictions(
    y_test, y_probs, ax=axes[2], color="green"
)
axes[2].set_title("Curva Precision-Recall", fontsize=14, pad=10)
axes[2].set_xlabel("Recall (Exhaustividad)", fontsize=12)
axes[2].set_ylabel("Precision (Precisión)", fontsize=12)
axes[2].grid(True, linestyle=":", alpha=0.6)

# Ajustar diseño y mostrar
plt.tight_layout()
plt.show()