
# ==========================================================
# DASHBOARD SIGNIFICANT EARTHQUAKES 1965-2016
# Versión optimizada - Ejercicio IA T4-B
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Configuración general

st.set_page_config(
    page_title="Análisis de eventos sísmicos",
    page_icon="🌎",
    layout="wide"
)

sns.set_theme(style="whitegrid")

# 2. Carga y limpieza de datos

@st.cache_data
def cargar_datos():

    ruta = Path(__file__).parent / "database.csv"
    df = pd.read_csv(ruta)

    df.columns = df.columns.str.strip()

    requeridas = ["Date", "Type", "Magnitude", "Depth"]

    faltantes = [
        c for c in requeridas if c not in df.columns
    ]

    if faltantes:
        raise ValueError(f"Columnas faltantes: {faltantes}")

    for columna in ["Magnitude", "Depth"]:
        df[columna] = pd.to_numeric(
            df[columna], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    df["Date"] = pd.to_datetime(
        df["Date"],
        format="mixed",
        errors="coerce",
        utc=True
    )

    df["Type"] = (
        df["Type"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Sin clasificar")
    )

    df = df.drop_duplicates()
    df["Year"] = df["Date"].dt.year

    return df


try:
    df = cargar_datos()

except Exception as error:
    st.error(f"Error al cargar el dataset: {error}")
    st.stop()


# 3. Encabezado

st.title("🌎 Análisis interactivo de eventos sísmicos")
st.subheader("Significant Earthquakes 1965–2016")

st.markdown("""
Este dashboard permite explorar los registros históricos
de eventos sísmicos, identificar patrones de magnitud,
analizar su profundidad y comprender su evolución temporal.
""")

# 4. Filtros interactivos

st.sidebar.header("Filtros del análisis")

magnitudes = df["Magnitude"].dropna()

if magnitudes.empty:
    st.error("No existen magnitudes válidas.")
    st.stop()

minimo = float(magnitudes.min())
maximo = float(magnitudes.max())

tipos = ["Todos"] + sorted(df["Type"].unique().tolist())


def restablecer_filtros():
    st.session_state["tipo"] = "Todos"

    if minimo < maximo:
        st.session_state["magnitud"] = (minimo, maximo)


st.sidebar.button(
    "Restablecer filtros",
    on_click=restablecer_filtros,
    use_container_width=True
)

tipo = st.sidebar.selectbox(
    "Tipo de evento sísmico",
    tipos,
    key="tipo"
)

if minimo < maximo:

    rango = st.sidebar.slider(
        "Rango de magnitud",
        min_value=minimo,
        max_value=maximo,
        value=(minimo, maximo),
        step=0.1,
        key="magnitud"
    )

else:
    rango = (minimo, maximo)

st.sidebar.caption(
    "Los filtros modifican los indicadores, "
    "las tablas y las visualizaciones descriptivas."
)

# 5. Aplicación eficiente de filtros

mascara = df["Magnitude"].between(rango[0], rango[1])

if tipo != "Todos":
    mascara = mascara & (df["Type"] == tipo)

datos = df.loc[mascara]

if datos.empty:
    st.warning(
        "No existen registros para los filtros seleccionados."
    )
    st.stop()

# 6. Indicadores dinámicos

cantidad = len(datos)
promedio = datos["Magnitude"].mean()
desviacion = datos["Magnitude"].std(ddof=1)

st.header("Indicadores principales")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Cantidad de registros",
    f"{cantidad:,}",
    help="Número de eventos que cumplen los filtros."
)

c2.metric(
    "Magnitud promedio",
    f"{promedio:.2f}",
    help="Promedio de las magnitudes registradas."
)

c3.metric(
    "Desviación estándar",
    f"{desviacion:.2f}"
    if pd.notna(desviacion)
    else "No disponible",
    help="Dispersión de las magnitudes respecto al promedio."
)

st.divider()

# 7. Funciones de visualización

def histograma(datos):

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        data=datos,
        x="Magnitude",
        bins=20,
        color="steelblue",
        ax=ax
    )

    ax.set_xlabel("Magnitud")
    ax.set_ylabel("Cantidad de eventos")
    fig.tight_layout()

    return fig


def evolucion_temporal(datos):

    validos = datos[
        datos["Year"].between(1965, 2016)
    ]

    if validos.empty:
        return None

    anual = (
        validos.groupby("Year")
        .size()
        .reindex(range(1965, 2017), fill_value=0)
        .reset_index(name="Eventos")
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.lineplot(
        data=anual,
        x="Year",
        y="Eventos",
        marker="o",
        color="seagreen",
        ax=ax
    )

    ax.set_xlabel("Año")
    ax.set_ylabel("Eventos registrados")
    fig.tight_layout()

    return fig


def dispersion(datos):

    validos = datos.dropna(
        subset=["Depth", "Magnitude"]
    )

    if validos.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=validos,
        x="Depth",
        y="Magnitude",
        hue="Type",
        alpha=0.5,
        ax=ax
    )

    ax.set_xlabel("Profundidad (km)")
    ax.set_ylabel("Magnitud")
    fig.tight_layout()

    return fig


def mostrar_grafico(fig):

    if fig is None:
        st.warning("No existen datos suficientes.")

    else:
        st.pyplot(fig)
        plt.close(fig)


# 8. Organización mediante pestañas

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Exploración",
    "📊 Visualizaciones",
    "📐 Validación estadística",
    "💡 Hallazgos",
    "🔍 Calidad de datos"
])


# 9. Exploración de registros

with tab1:

    st.subheader("Exploración de registros")

    columnas = [
        "Date", "Type", "Magnitude",
        "Depth", "Latitude", "Longitude"
    ]

    columnas = [
        c for c in columnas if c in datos.columns
    ]

    tabla = datos[columnas].copy()

    tabla["Date"] = tabla["Date"].dt.strftime(
        "%d/%m/%Y"
    )

    tabla = tabla.rename(columns={
        "Date": "Fecha",
        "Type": "Tipo de evento",
        "Magnitude": "Magnitud",
        "Depth": "Profundidad (km)",
        "Latitude": "Latitud",
        "Longitude": "Longitud"
    })

    st.dataframe(
        tabla,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Descargar registros completos filtrados",
        datos.to_csv(index=False).encode("utf-8"),
        file_name="eventos_sismicos_filtrados.csv",
        mime="text/csv"
    )


# 10. Visualizaciones

with tab2:

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Distribución de magnitudes")

        mostrar_grafico(histograma(datos))

        st.caption(
            "Permite identificar los rangos de magnitud "
            "más frecuentes dentro de la selección."
        )

    with col2:

        st.subheader("Evolución temporal")

        mostrar_grafico(evolucion_temporal(datos))

        st.caption(
            "Representa la cantidad de eventos registrados "
            "por año, no necesariamente todos los eventos ocurridos."
        )

    st.subheader("Profundidad frente a magnitud")

    mostrar_grafico(dispersion(datos))

    st.caption(
        "La asociación visual entre profundidad y magnitud "
        "no demuestra una relación de causalidad."
    )


# 11. Validación estadística

with tab3:

    st.subheader("Prueba de hipótesis - Tarea 3")

    st.info(
        "Esta sección permite incorporar los resultados "
        "reales del análisis inferencial desarrollado "
        "en la actividad anterior."
    )

    with st.form("validacion_estadistica"):

        prueba = st.selectbox(
            "Prueba estadística",
            [
                "Seleccionar",
                "t de Student",
                "Chi-cuadrado",
                "Otra prueba"
            ]
        )

        h0 = st.text_input("Hipótesis nula (H0)")
        h1 = st.text_input("Hipótesis alternativa (H1)")

        estadistico = st.text_input(
            "Estadístico obtenido"
        )

        valor_p = st.text_input(
            "Valor p real obtenido"
        )

        alfa = st.selectbox(
            "Nivel de significancia",
            [0.01, 0.05, 0.10],
            index=1
        )

        evaluar = st.form_submit_button(
            "Interpretar resultados"
        )

    if evaluar:

        try:

            p = float(valor_p.replace(",", "."))

            if not 0 <= p <= 1:
                raise ValueError

            if (
                prueba == "Seleccionar"
                or not h0.strip()
                or not h1.strip()
                or not estadistico.strip()
            ):

                st.warning(
                    "Complete todos los campos de la prueba."
                )

            else:

                st.write("Prueba:", prueba)
                st.write("Hipótesis nula:", h0)
                st.write("Hipótesis alternativa:", h1)
                st.write("Estadístico:", estadistico)
                st.write("Valor p:", f"{p:.6g}")
                st.write("Significancia:", alfa)

                if p <= alfa:

                    st.success(
                        "Existe evidencia estadística "
                        "suficiente para rechazar H0."
                    )

                else:

                    st.info(
                        "No existe evidencia estadística "
                        "suficiente para rechazar H0."
                    )

                st.caption(
                    "La interpretación depende de los resultados "
                    "ingresados y no se recalcula con los filtros."
                )

        except ValueError:

            st.error("Ingrese un valor p válido entre 0 y 1.")


# 12. Hallazgos y recomendaciones

with tab4:

    st.subheader("Hallazgos principales")

    st.markdown(f"""
    - La selección contiene **{cantidad:,} eventos**.
    - La magnitud promedio es de **{promedio:.2f}**.
    - La magnitud máxima registrada es de
      **{datos["Magnitude"].max():.2f}**.
    - La magnitud mínima registrada es de
      **{datos["Magnitude"].min():.2f}**.
    """)

    if pd.notna(desviacion):

        st.write(
            f"La desviación estándar es {desviacion:.2f}. "
            "Este indicador describe cuánto varían "
            "las magnitudes respecto a su promedio."
        )

    fechas_validas = datos[
        datos["Year"].between(1965, 2016)
    ]

    if not fechas_validas.empty:

        frecuencia = fechas_validas.groupby("Year").size()

        mayor = frecuencia.max()

        anios = frecuencia[
            frecuencia == mayor
        ].index.tolist()

        texto_anios = ", ".join(
            str(int(a)) for a in anios
        )

        st.write(
            f"Año(s) con mayor número de registros: "
            f"{texto_anios}, con {mayor} eventos por año."
        )

    st.subheader("Recomendaciones")

    st.markdown("""
    - Fortalecer la calidad de los registros sísmicos.
    - Complementar el análisis con información geológica.
    - Consultar fuentes oficiales para la gestión del riesgo.
    - Diferenciar asociación estadística de causalidad.
    - Evitar utilizar estos resultados como predicciones
      de futuros terremotos.
    """)


# 13. Calidad de datos

with tab5:

    st.subheader("Evaluación de calidad del dataset")

    calidad = pd.DataFrame({
        "Variable": ["Date", "Magnitude", "Depth"],
        "Valores faltantes o inválidos": [
            df["Date"].isna().sum(),
            df["Magnitude"].isna().sum(),
            df["Depth"].isna().sum()
        ]
    })

    st.dataframe(
        calidad,
        hide_index=True,
        use_container_width=True
    )

    fuera_periodo = (
        df["Year"].notna()
        & ~df["Year"].between(1965, 2016)
    ).sum()

    st.write(
        "Fechas fuera del periodo analizado:",
        fuera_periodo
    )

    st.caption(
        "Los registros sin magnitud válida se excluyen "
        "del análisis filtrado. Las fechas inválidas y "
        "profundidades faltantes se excluyen únicamente "
        "de las visualizaciones correspondientes."
    )


# 14. Pie de página

st.divider()

st.caption(
    "Fuente: Significant Earthquakes 1965–2016 | "
    "Tarea 4 - UNAD | Python y Streamlit | "
    "Versión optimizada T4-B"
)
