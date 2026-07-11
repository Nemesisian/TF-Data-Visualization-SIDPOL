# Perfiles territoriales SIDPOL - PCA y t-SNE

Aplicación local unificada en Streamlit para explorar la incidencia delictiva, la brecha operativa policial y los perfiles territoriales distritales mediante PCA y t-SNE.

## Requisitos

- Python 3.10 o superior.
- El archivo `sidpol_analitico_final.csv` debe estar en la misma carpeta que `app.py`.
- Ejecutar los comandos desde CMD.

## Ejecucion

1. Abrir CMD y entrar a la carpeta del proyecto:

```cmd
cd "C:\Users\Ian\Documents\UPC\9 ciclo\Data visualitation\TF"
```

2. Crear el entorno virtual:

```cmd
python -m venv .venv
```

3. Activar el entorno virtual:

```cmd
.venv\Scripts\activate
```

4. Instalar las dependencias:

```cmd
pip install -r requirements.txt
```

5. Ejecutar la aplicacion:

```cmd
streamlit run app.py
```

6. Abrir la URL que muestra Streamlit, normalmente:

```text
http://localhost:8501
```

## Estructura del proyecto

```text
.
|-- app.py
|-- requirements.txt
|-- README.md
|-- sidpol_analitico_final.csv
|-- outputs/
|   |-- resultados_pca.csv
|   `-- resultados_tsne.csv
`-- src/
    |-- charts.py
    |-- data_processing.py
    |-- dimensionality_reduction.py
    `-- __init__.py
```

## Notas de uso

- La aplicacion carga el dataset local `sidpol_analitico_final.csv`.
- El dashboard general reproduce los indicadores y visualizaciones principales del libro de Tableau.
- Los resultados de PCA y t-SNE se recalculan según los filtros seleccionados en la interfaz.
- Los resultados se exportan únicamente mediante los botones de descarga; navegar por la aplicación no modifica `outputs/`.
- Para cerrar la aplicacion, volver a CMD y presionar `Ctrl + C`.

## Problemas frecuentes

Si CMD no reconoce `python`, probar:

```cmd
py -m venv .venv
```

Luego activar el entorno:

```cmd
.venv\Scripts\activate
```

Si Streamlit indica que el puerto `8501` esta ocupado, ejecutar en otro puerto:

```cmd
streamlit run app.py --server.port 8502
```
