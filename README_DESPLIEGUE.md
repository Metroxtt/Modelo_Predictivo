# DataCo · Predictor de riesgo de retraso (Streamlit)

## Contenido
- `app.py`: la aplicación, con 4 pestañas (predicción, panel, simulador y lote).
- `modelo_retraso.joblib`: el pipeline entrenado (escalado + One-Hot + Regresión Logística).
- `metadatos_modelo.json`: las categorías válidas, las métricas y las promesas por modalidad.
- `muestra_pedidos.csv.gz`: 8 000 pedidos para el panel y el simulador.
- `requirements.txt`: las versiones fijadas. **No las cambies**: el modelo se serializó con scikit-learn 1.10.0.

## Requisito: Python 3.12 o 3.13
Las versiones fijadas (numpy 2.5.3, pandas 3.0.5, scikit-learn 1.10.0) **no instalan en Python 3.11**. Si no tienes 3.12, descárgalo de https://www.python.org/downloads/ y verifica con `py -0` que aparece `-V:3.12`.

## Ejecución local (Windows)
```powershell
cd INFORME_FINAL\app
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
Si ya creaste un `.venv` con 3.11, bórralo primero: `deactivate; Remove-Item -Recurse -Force .venv`.

Luego abre http://localhost:8501

## Despliegue en Streamlit Community Cloud (gratis)
1. Crea un repositorio en GitHub (puede ser privado) y sube el contenido de esta carpeta `app`.
2. Entra a https://share.streamlit.io con tu cuenta de GitHub.
3. Haz clic en **Create app**, elige el repositorio y la rama, y en *Main file path* escribe `app.py`.
4. En *Advanced settings* elige **Python 3.12** (o 3.13) y luego haz clic en **Deploy**.
5. Copia la URL `https://....streamlit.app` y pégala en la sección 8.5 del informe.

## Reentrenar el modelo
```bash
python ../codigo/01_analisis_modelado.py --base ../../DataCo_SQLServer_PA1/datos/base_analitica_lineas.csv.gz --salida ../
```
