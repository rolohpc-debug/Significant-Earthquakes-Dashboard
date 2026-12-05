
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 2. Configuración de la página
st.set_page_config(
    page_title="Análisis de eventos sísmicos",
    page_icon="🌎",
    layout="wide"
)

sns.set_theme(style="whitegrid")

# 3. Carga y limpieza del dataset
@st.cache_data
def cargar_datos():

    df = pd.read_csv("database.csv")

    # Eliminar espacios en los nombres de las columnas
    df.columns = df.columns.str.strip()

    # Validar columnas requeridas
    requeridas = ["Date", "Type", "Magnitude", "Depth"]

    faltantes = [
        columna for columna in requeridas
        if columna not in df.columns
    ]

    if faltantes:
        raise ValueError(f"Columnas faltantes: {faltantes}")

    # Conversión de variables numéricas
    df["Magnitude"] = pd.to_numeric(
        df["Magnitude"], errors="coerce"
    )

    df["Depth"] = pd.to_numeric(
        df["Depth"], errors="coerce"
    )

    # Tratamiento de valores infinitos
    df[["Magnitude", "Depth"]] = (
        df[["Magnitude", "Depth"]]
        .replace([np.inf, -np.inf], np.nan)
    )

    # Tratamiento de fechas con formatos inconsistentes
    df["Date"] = pd.to_datetime(
        df["Date"],
        format="mixed",
        errors="coerce",
        utc=True
    )

    # Normalización de la variable categórica
    df["Type"] = (
        df["Type"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Sin clasificar")
    )

    # Eliminar registros duplicados
    df = df.drop_duplicates()

    # Extraer el año
    df["Year"] = df["Date"].dt.year

    return df


try:
    df = cargar_datos()

except (FileNotFoundError, ValueError) as error:
    st.error(f"No fue posible cargar el dataset: {error}")
    st.stop()


# 4. Título y descripción
st.title("🌎 Análisis interactivo de eventos sísmicos")

st.subheader("Significant Earthquakes 1965–2016")

st.markdown("""
Este dashboard permite explorar el comportamiento histórico
de los eventos sísmicos mediante el análisis de su magnitud,
profundidad, frecuencia y clasificación.
""")


# 5. Barra lateral de filtros
st.sidebar.header("Filtros del análisis")

tipos = sorted(df["Type"].unique().tolist())

tipo_seleccionado = st.sidebar.selectbox(
    "Tipo de evento sísmico",
    ["Todos"] + tipos
)

magnitudes_validas = df["Magnitude"].dropna()

if magnitudes_validas.empty:
    st.error("No existen magnitudes válidas para analizar.")
    st.stop()

magnitud_min = float(magnitudes_validas.min())
magnitud_max = float(magnitudes_validas.max())

if magnitud_min < magnitud_max:

    rango_magnitud = st.sidebar.slider(
        "Rango de magnitud",
        min_value=magnitud_min,
        max_value=magnitud_max,
        value=(magnitud_min, magnitud_max),
        step=0.1
    )

else:
    rango_magnitud = (magnitud_min, magnitud_max)
    st.sidebar.info(f"Magnitud disponible: {magnitud_min}")


# 6. Aplicación de filtros
df_filtrado = df.copy()

if tipo_seleccionado != "Todos":
    df_filtrado = df_filtrado[
        df_filtrado["Type"] == tipo_seleccionado
    ]

df_filtrado = df_filtrado[
    df_filtrado["Magnitude"].between(
        rango_magnitud[0],
        rango_magnitud[1]
    )
]

# Validación de filtros sin resultados
if df_filtrado.empty:
    st.warning(
        "No existen registros para los filtros seleccionados. "
        "Modifique los criterios de búsqueda."
    )
    st.stop()


# 7. Indicadores estadísticos dinámicos
st.header("Indicadores principales")

cantidad = len(df_filtrado)
promedio = df_filtrado["Magnitude"].mean()
desviacion = df_filtrado["Magnitude"].std(ddof=1)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Cantidad de registros",
    f"{cantidad:,}"
)

col2.metric(
    "Magnitud promedio",
    f"{promedio:.2f}"
)

col3.metric(
    "Desviación estándar",
    f"{desviacion:.2f}"
    if pd.notna(desviacion)
    else "No disponible"
)


# 8. Tabla interactiva
st.header("Exploración de registros")

st.dataframe(
    df_filtrado,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    label="Descargar datos filtrados",
    data=df_filtrado.to_csv(index=False).encode("utf-8"),
    file_name="eventos_sismicos_filtrados.csv",
    mime="text/csv"
)


# 9. Visualizaciones
st.header("Visualización de resultados")

grafico1, grafico2 = st.columns(2)

# Gráfico 1: Histograma de magnitudes
with grafico1:

    st.subheader("Distribución de magnitudes")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        data=df_filtrado,
        x="Magnitude",
        bins=20,
        color="steelblue",
        ax=ax
    )

    ax.set_xlabel("Magnitud")
    ax.set_ylabel("Frecuencia")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# Gráfico 2: Evolución temporal
with grafico2:

    st.subheader("Evolución temporal de eventos")

    datos_temporales = df_filtrado[
        df_filtrado["Year"].between(1965, 2016)
    ]

    if datos_temporales.empty:

        st.warning("No existen fechas válidas para graficar.")

    else:

        eventos_anuales = (
            datos_temporales
            .groupby("Year")
            .size()
            .reindex(range(1965, 2017), fill_value=0)
            .reset_index(name="Eventos")
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.lineplot(
            data=eventos_anuales,
            x="Year",
            y="Eventos",
            marker="o",
            color="seagreen",
            ax=ax
        )

        ax.set_xlabel("Año")
        ax.set_ylabel("Eventos registrados")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# Gráfico 3: Profundidad frente a magnitud
st.subheader("Relación entre profundidad y magnitud")

datos_dispersion = df_filtrado.dropna(
    subset=["Depth", "Magnitude"]
)

if datos_dispersion.empty:

    st.warning("No existen datos suficientes de profundidad.")

else:

    fig, ax = plt.subplots(figsize=(12, 5))

    sns.scatterplot(
        data=datos_dispersion,
        x="Depth",
        y="Magnitude",
        hue="Type",
        alpha=0.6,
        ax=ax
    )

    ax.set_xlabel("Profundidad (km)")
    ax.set_ylabel("Magnitud")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.caption(
    "La dispersión permite explorar asociaciones entre variables, "
    "pero no demuestra relaciones de causalidad."
)


# 10. Validación estadística - Tarea 3
st.header("Validación estadística")

st.info(
    "Ingrese los resultados reales de la prueba de hipótesis "
    "desarrollada en la Tarea 3."
)

with st.expander("Resultados de la prueba de hipótesis"):

    prueba = st.selectbox(
        "Prueba estadística utilizada",
        [
            "Seleccionar",
            "Prueba t de Student",
            "Prueba chi-cuadrado",
            "Otra prueba"
        ]
    )

    hipotesis_nula = st.text_input(
        "Hipótesis nula (H0)"
    )

    hipotesis_alternativa = st.text_input(
        "Hipótesis alternativa (H1)"
    )

    estadistico = st.text_input(
        "Estadístico obtenido"
    )

    valor_p = st.number_input(
        "Valor p obtenido",
        min_value=0.0,
        max_value=1.0,
        value=None,
        format="%.10f"
    )

    alfa = st.selectbox(
        "Nivel de significancia",
        [0.01, 0.05, 0.10],
        index=1
    )

    if (
        prueba != "Seleccionar"
        and hipotesis_nula.strip()
        and hipotesis_alternativa.strip()
        and estadistico.strip()
        and valor_p is not None
    ):

        st.write("Prueba aplicada:", prueba)
        st.write("Estadístico:", estadistico)
        st.write("Valor p:", valor_p)
        st.write("Nivel de significancia:", alfa)

        if valor_p <= alfa:

            st.success(
                "Se rechaza la hipótesis nula al nivel "
                "de significancia seleccionado."
            )

        else:

            st.info(
                "No existe evidencia estadística suficiente "
                "para rechazar la hipótesis nula."
            )

        st.caption(
            "Estos resultados corresponden a la prueba ingresada "
            "de la Tarea 3 y no se recalculan con los filtros."
        )

    else:

        st.warning(
            "Complete los resultados reales para obtener "
            "la interpretación estadística."
        )


# 11. Hallazgos dinámicos
st.header("Hallazgos y recomendaciones")

st.markdown(f"""
### Hallazgos principales

- La selección actual contiene **{cantidad:,} eventos registrados**.
- La magnitud promedio es de **{promedio:.2f}**.
- La mayor magnitud registrada en la selección es de
  **{df_filtrado["Magnitude"].max():.2f}**.
""")

if pd.notna(desviacion):

    st.write(
        f"La desviación estándar es de {desviacion:.2f}, "
        "lo que permite conocer la dispersión de las magnitudes "
        "respecto a su promedio."
    )

if not datos_temporales.empty:

    frecuencia_anual = datos_temporales.groupby("Year").size()
    anio_maximo = int(frecuencia_anual.idxmax())

    st.write(
        f"El año {anio_maximo} presenta la mayor cantidad "
        "de registros dentro de la selección analizada "
        "(o comparte el máximo con otros años)."
    )

st.markdown("""
### Recomendaciones

- Fortalecer la calidad y actualización de los registros sísmicos.
- Utilizar los filtros para identificar patrones históricos.
- Complementar el análisis con información geográfica y geológica.
- Consultar fuentes oficiales para la gestión del riesgo sísmico.
- Evitar interpretar asociaciones estadísticas como causalidad.
- No utilizar este dashboard como herramienta de predicción sísmica.
""")


# 12. Calidad de los datos
st.header("Calidad de los datos")

with st.expander("Consultar valores faltantes e inconsistencias"):

    calidad = pd.DataFrame({
        "Variable": ["Magnitude", "Depth", "Date"],
        "Valores faltantes o inválidos": [
            df["Magnitude"].isna().sum(),
            df["Depth"].isna().sum(),
            df["Date"].isna().sum()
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

    st.write("Fechas fuera del periodo estudiado:", fuera_periodo)

    st.caption(
        "Los registros sin magnitud válida se excluyen de los "
        "filtros. Las fechas inválidas y profundidades faltantes "
        "se excluyen únicamente de los gráficos correspondientes."
    )


# 13. Pie de página
st.divider()

st.caption(
    "Fuente: Significant Earthquakes 1965–2016 | "
    "Dashboard académico desarrollado con Python y Streamlit."
)
