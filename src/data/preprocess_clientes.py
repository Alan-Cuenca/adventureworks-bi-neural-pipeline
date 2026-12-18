import sys
from pathlib import Path

# Definir la raíz del proyecto y agregarla a sys.path para importaciones absolutas
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.data.utils import aplicar_z_score, aplicar_one_hot_encoding, guardar_dataset

def preprocess_clientes():
    """
    Función principal para el procesamiento de los datos de Clientes B2C.
    Realiza limpieza, análisis visual (pairplot), normalización (Z-Score),
    codificación One-Hot y guarda el resultado.
    """
    print("[Clientes B2C] Iniciando preprocesamiento...")
    
    # Ruta del archivo fuente y directorio de gráficos utilizando pathlib
    ruta_entrada = PROJECT_ROOT / "data" / "raw" / "dataset_clientes_final.csv"
    ruta_graficos = PROJECT_ROOT / "outputs" / "figures"
    
    # 1. Carga de Datos
    try:
        df = pd.read_csv(ruta_entrada, encoding="utf-8")
        print(f"[Clientes B2C] Datos cargados correctamente. Dimensiones: {df.shape}")
    except Exception as e:
        print(f"[Error] No se pudo leer el archivo de clientes: {e}")
        raise e
        
    # 2. Limpieza Inicial
    # Eliminar columna NombreCompleto
    if "NombreCompleto" in df.columns:
        df = df.drop(columns=["NombreCompleto"])
        print("[Clientes B2C] Columna 'NombreCompleto' eliminada de forma exitosa.")
    else:
        print("[Advertencia] La columna 'NombreCompleto' no se encontró en el dataset.")
        
    # Conservamos CustomerKey intacta tal como se indicó en los requisitos.

    # 3. Generación de Gráfica Pairplot (Matriz de Dispersión)
    # Generar antes de transformar los datos.
    columnas_pairplot = ["Edad", "IngresosAnuales", "Total_Ventas", "Promedio_Transaccion", "Género"]
    
    # Filtrar solo columnas existentes para evitar errores
    columnas_pairplot_validas = [col for col in columnas_pairplot if col in df.columns]
    
    if len(columnas_pairplot_validas) >= 2:
        print("[Clientes B2C] Generando gráfica de tipo pairplot...")
        try:
            ruta_graficos.mkdir(parents=True, exist_ok=True)
            
            # Configurar estilo estético
            sns.set_theme(style="ticks")
            
            # Generar pairplot filtrando el subconjunto de variables
            df_pairplot = df[columnas_pairplot_validas]
            
            # Si 'Género' está disponible, se usa para colorear las clases (hue)
            hue_param = "Género" if "Género" in df_pairplot.columns else None
            
            g = sns.pairplot(
                df_pairplot,
                hue=hue_param,
                palette="husl",
                markers=["o", "s"],
                diag_kind="kde",
                plot_kws={"alpha": 0.6, "edgecolor": "none", "s": 30}
            )
            
            g.fig.suptitle("Matriz de Dispersión (Pairplot) de Clientes por Género", y=1.02, fontsize=14, fontweight="bold")
            
            ruta_pairplot = ruta_graficos / "clientes_pairplot_distribucion.png"
            g.savefig(ruta_pairplot, dpi=300, bbox_inches="tight")
            plt.close()
            print(f"[Clientes B2C] Gráfica guardada en: {ruta_pairplot}")
        except Exception as e:
            print(f"[Advertencia] No se pudo generar la gráfica pairplot: {e}")
    else:
        print("[Advertencia] No hay suficientes columnas válidas disponibles para generar el pairplot.")

    # 4. Transformación de Variables (Z-Score)
    columnas_zscore = [
        "Edad", "IngresosAnuales", "Total_Ventas", "Promedio_Transaccion",
        "Cantidad_Transacciones", "Total_Profit", "Promedio_Profit",
        "Cantidad_Articulos", "Ticket_Promedio", "Margen_Promedio_%",
        "Valor_Vida_Cliente"
    ]
    print("[Clientes B2C] Aplicando estandarización Z-Score...")
    df = aplicar_z_score(df, columnas_zscore)
    
    # 5. Transformación de Variables (One-Hot Encoding)
    columnas_onehot = ["Género", "EstadoCivil", "NivelEducativo", "Ciudad", "País"]
    print("[Clientes B2C] Aplicando codificación One-Hot...")
    df = aplicar_one_hot_encoding(df, columnas_onehot)
    
    # 6. Guardado
    try:
        guardar_dataset(df, "clientes_procesado.csv")
        print("[Clientes B2C] Preprocesamiento finalizado con éxito.\n")
    except Exception as e:
        print(f"[Error] Falló el guardado del dataset de clientes procesados: {e}")
        raise e

if __name__ == "__main__":
    preprocess_clientes()
