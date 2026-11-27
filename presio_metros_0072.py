# =====================================================
# EJEMPLO: Predicción de PRECIO DE CASA a partir de M²
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
# catherine eileen huerta rascon NC = 0072
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression # type: ignore
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.metrics import mean_squared_error, r2_score # type: ignore

# 2️⃣ CREAR LOS DATOS (30 casas registradas)
np.random.seed(7)
metros_cuadrados = np.linspace(50, 200, 30).reshape(-1, 1)  # casas de 50 m² a 200 m²

# Precio base (en miles): empieza en $40k y sube ~$1.5k por cada m² + ruido
precios = 40 + 1.5 * metros_cuadrados.flatten() + np.random.normal(0, 15, 30)

datos = pd.DataFrame({
    'Metros_Cuadrados': metros_cuadrados.flatten(),
    'Precio_Miles': precios
})

print("📊 Primeras 5 casas registradas:")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Metros_Cuadrados']]
y = datos['Precio_Miles']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")
print(f"📐 Fórmula: Precio = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Metros_Cuadrados")

# 7️⃣ PREDECIR NUEVOS TAMAÑOS DE CASA (210 m² a 300 m²)
metros_nuevos = pd.DataFrame({
    'Metros_Cuadrados': np.arange(210, 310, 10)
})
precios_estimados = modelo.predict(metros_nuevos)

print("\n🔮 Predicción de precio para casas más grandes:")
for m, p in zip(metros_nuevos['Metros_Cuadrados'], precios_estimados):
    print(f"   {m:3d} m² → ${p:,.2f} mil")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos
sns.scatterplot(x=X_train['Metros_Cuadrados'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Metros_Cuadrados'], y=y_test,
                color='crimson', s=100, marker='X', label='Prueba')

# Línea de tendencia histórica
x_linea = pd.DataFrame({
    'Metros_Cuadrados': np.linspace(50, 200, 30)
})
y_linea = modelo.predict(x_linea)
plt.plot(x_linea['Metros_Cuadrados'], y_linea, color='green', linewidth=2, label='Modelo (histórico)')

# Predicción para tamaños mayores (zona punteada)
plt.plot(metros_nuevos['Metros_Cuadrados'], precios_estimados, color='purple',
         linewidth=2, linestyle='--', marker='o', label='Predicción (casas más grandes)')

plt.title('🏠 Predicción del Precio de una Casa según sus Metros Cuadrados 0072', fontsize=14, fontweight='bold')
plt.xlabel('Superficie (m²)')
plt.ylabel('Precio (en miles de $)')
plt.legend()
plt.tight_layout()
plt.show()
print("catherine rascon huerta NC = 0072")