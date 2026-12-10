# -*- coding: utf-8 -*-
"""
DataCo – Predictor de riesgo de retraso en entregas (Streamlit)
Producto Académico 02 · Analítica de Datos · USS 2026-II

Ejecutar:  streamlit run app.py
Archivos requeridos en la misma carpeta:
  modelo_retraso.joblib    -> Pipeline (StandardScaler + One-Hot + Regresión Logística)
  metadatos_modelo.json    -> categorías válidas, métricas y valores por defecto
  muestra_pedidos.csv.gz   -> 8 000 pedidos para el panel analítico y el simulador
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="DataCo · Riesgo de retraso", page_icon="🚚", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load(BASE / "modelo_retraso.joblib")


@st.cache_data
def cargar_meta_y_muestra():
    meta = json.loads((BASE / "metadatos_modelo.json").read_text(encoding="utf-8"))
    muestra = pd.read_csv(BASE / "muestra_pedidos.csv.gz", parse_dates=["FechaPedido"])
    return meta, muestra


modelo = cargar_modelo()
meta, muestra = cargar_meta_y_muestra()
NUM, CAT, CATS = meta["num"], meta["cat"], meta["categorias"]
PROMESA = meta["promesa_actual"]           # días prometidos por modalidad en la fuente
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]


def recomendar(prob, modalidad):
    """Reglas prescriptivas derivadas del análisis (sección 9 del informe)."""
    acciones = []
    if modalidad == "First Class":
        acciones.append("First Class se entregó en 2 días en el 100 % de los pedidos y promete 1: "
                        "comunicar al cliente una promesa de 2 días evita el retraso.")
    if modalidad == "Second Class":
        acciones.append("Second Class tarda lo mismo que Standard (≈4 días) pero promete 2: "
                        "ofrecer Standard o recalibrar la promesa a 4 días.")
    if prob >= 0.70:
        acciones.append("Riesgo ALTO: priorizar el pedido en el centro de distribución y notificar "
                        "proactivamente la fecha estimada al cliente.")
    elif prob >= 0.45:
        acciones.append("Riesgo MEDIO: monitorear el despacho y evitar promesas de plazo agresivas.")
    else:
        acciones.append("Riesgo BAJO: flujo normal de despacho.")
    return acciones


st.title("🚚 DataCo · Predictor de riesgo de retraso en entregas")
st.caption("Modelo de Regresión Logística entrenado con 62 897 pedidos evaluables (2015–2018). "
           f"AUC de prueba = {meta['metricas']['AUC']:.3f} · Accuracy = {meta['metricas']['Accuracy']:.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predicción de un pedido", "📊 Panel analítico",
                                  "🧪 Simulador de escenarios", "📁 Predicción por lote"])

# ------------------------------------------------------------------ TAB 1
with tab1:
    st.subheader("Entrada de datos del pedido")
    c1, c2, c3 = st.columns(3)
    with c1:
        modalidad = st.selectbox("Modalidad de envío", CATS["Modalidad"], index=CATS["Modalidad"].index("Standard Class"))
        mercado = st.selectbox("Mercado", CATS["Mercado"])
        region = st.selectbox("Región de destino", meta["region_por_mercado"][mercado])
    with c2:
        segmento = st.selectbox("Segmento del cliente", CATS["Segmento"])
        tipo = st.selectbox("Tipo de transacción", CATS["TipoTransaccion"])
        depto = st.selectbox("Departamento principal", CATS["DepartamentoPrincipal"])
    with c3:
        unidades = st.number_input("Unidades", 1, 100, 4)
        lineas = st.number_input("Líneas (productos distintos)", 1, 10, 2)
        bruto = st.number_input("Monto bruto (u. m.)", 1.0, 5000.0, 500.0, step=10.0)
        tasa_desc = st.slider("Tasa de descuento", 0.0, 0.25, 0.10, 0.01)
        fecha = st.date_input("Fecha del pedido")

    descuento = round(bruto * tasa_desc, 2)
    neto = bruto - descuento
    fila = pd.DataFrame([{
        "DiasProgramados": PROMESA[modalidad], "NumLineas": lineas, "Unidades": unidades,
        "MontoBruto": bruto, "Descuento": descuento, "TasaDescuento": tasa_desc, "MontoNeto": neto,
        "Beneficio": neto * 0.12, "NumDepartamentos": 1, "Mes": fecha.month, "DiaSemana": fecha.weekday(),
        "Modalidad": modalidad, "Mercado": mercado, "Region": region, "Segmento": segmento,
        "TipoTransaccion": tipo, "DepartamentoPrincipal": depto}])

    if st.button("Calcular riesgo de retraso", type="primary"):
        prob = float(modelo.predict_proba(fila[NUM + CAT])[0, 1])
        nivel = "ALTO" if prob >= .70 else "MEDIO" if prob >= .45 else "BAJO"
        r1, r2, r3 = st.columns(3)
        r1.metric("Probabilidad de retraso", f"{100*prob:.1f} %")
        r2.metric("Nivel de riesgo", nivel)
        r3.metric("Promesa de entrega de la modalidad", f"{PROMESA[modalidad]} día(s)")
        st.progress(prob)
        st.markdown("**Recomendaciones automáticas**")
        for a in recomendar(prob, modalidad):
            st.write("• " + a)
        st.caption(f"Monto neto calculado: {neto:,.2f} u. m. · Día de la semana: {DIAS[fecha.weekday()]}. "
                   "Las variables se escalan y codifican (One-Hot) dentro del pipeline antes de aplicar "
                   "p = 1 / (1 + e^-(β0 + Σβi·xi)).")

# ------------------------------------------------------------------ TAB 2
with tab2:
    st.subheader("Panel analítico (muestra de 8 000 pedidos)")
    fm = st.multiselect("Filtrar por mercado", CATS["Mercado"], default=CATS["Mercado"])
    d = muestra[muestra.Mercado.isin(fm)]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pedidos", f"{len(d):,}")
    k2.metric("% retrasados", f"{100*d.EsRetrasado.mean():.1f} %")
    k3.metric("Días reales promedio", f"{d.DiasReales.mean():.2f}")
    k4.metric("Ticket neto promedio", f"{d.MontoNeto.mean():,.0f} u. m.")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**% de retraso por modalidad**")
        st.bar_chart((100 * d.groupby("Modalidad").EsRetrasado.mean()).rename("% retraso"))
    with g2:
        st.markdown("**Días prometidos vs. reales por modalidad**")
        st.bar_chart(d.groupby("Modalidad")[["DiasProgramados", "DiasReales"]].mean(), stack=False)
    st.markdown("**Tendencia mensual de la tasa de retraso**")
    st.line_chart((100 * d.set_index("FechaPedido").resample("MS").EsRetrasado.mean()).rename("% retraso"))

# ------------------------------------------------------------------ TAB 3
with tab3:
    st.subheader("Simulador prescriptivo: recalibrar la promesa de entrega")
    st.write("Ajusta los días prometidos por modalidad. El simulador recalcula cuántos pedidos "
             "históricos habrían sido retrasados (DíasReales > DíasPrometidos).")
    s = st.columns(4)
    nueva = {}
    for col, m in zip(s, ["First Class", "Same Day", "Second Class", "Standard Class"]):
        nueva[m] = col.slider(m, 0, 6, int(PROMESA[m]))
    mejora_op = st.slider("Mejora operativa: días que se reducen en el tránsito real (Second y Standard)", 0, 2, 0)
    sim = muestra.copy()
    msk = sim.Modalidad.isin(["Second Class", "Standard Class"])
    sim.loc[msk, "DiasReales"] = (sim.loc[msk, "DiasReales"] - mejora_op).clip(lower=1)
    antes = (muestra.DiasReales > muestra.Modalidad.map(PROMESA)).mean()
    despues = (sim.DiasReales > sim.Modalidad.map(nueva)).mean()
    a, b, c = st.columns(3)
    a.metric("Tasa de retraso actual", f"{100*antes:.1f} %")
    b.metric("Tasa de retraso simulada", f"{100*despues:.1f} %", f"{100*(despues-antes):+.1f} pp", delta_color="inverse")
    c.metric("Promesa media (días)", f"{np.mean(list(nueva.values())):.1f}")
    st.bar_chart(pd.DataFrame({
        "Actual": 100 * muestra.assign(t=muestra.DiasReales > muestra.Modalidad.map(PROMESA)).groupby("Modalidad").t.mean(),
        "Simulado": 100 * sim.assign(t=sim.DiasReales > sim.Modalidad.map(nueva)).groupby("Modalidad").t.mean()}), stack=False)
    st.caption("Advertencia: alargar la promesa reduce el retraso percibido pero puede afectar la conversión; "
               "debe evaluarse junto con el precio de cada modalidad.")

# ------------------------------------------------------------------ TAB 4
with tab4:
    st.subheader("Predicción por lote (CSV)")
    st.write("Suba un CSV con las columnas: " + ", ".join(NUM + CAT))
    plantilla = muestra[NUM + CAT].head(20)
    st.download_button("Descargar plantilla de ejemplo", plantilla.to_csv(index=False).encode("utf-8"),
                       "plantilla_pedidos.csv", "text/csv")
    up = st.file_uploader("Archivo CSV", type="csv")
    lote = pd.read_csv(up) if up is not None else plantilla.copy()
    faltan = [c for c in NUM + CAT if c not in lote.columns]
    if faltan:
        st.error(f"Faltan columnas: {faltan}")
    else:
        lote["ProbRetraso"] = modelo.predict_proba(lote[NUM + CAT])[:, 1].round(4)
        lote["Riesgo"] = pd.cut(lote.ProbRetraso, [-.01, .45, .70, 1], labels=["BAJO", "MEDIO", "ALTO"])
        st.dataframe(lote[["Modalidad", "Mercado", "Region", "MontoNeto", "ProbRetraso", "Riesgo"]], use_container_width=True)
        st.download_button("Exportar resultados", lote.to_csv(index=False).encode("utf-8"),
                           "predicciones_retraso.csv", "text/csv")
