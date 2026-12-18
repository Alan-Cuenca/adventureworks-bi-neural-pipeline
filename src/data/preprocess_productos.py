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

def preprocess_productos():
    """
    Función principal para el procesamiento del Catálogo de Productos.
    Realiza limpieza, análisis visual (pairplot), normalización (Z-Score),
    codificación One-Hot y guarda el resultado.
    """
    print("[Productos] Iniciando preprocesamiento...")
    
    # Ruta del archivo fuente y directorio de gráficos utilizando pathlib
    ruta_entrada = PROJECT_ROOT / "data" / "raw" / "dataset_productos_inventario.csv"
    ruta_graficos = PROJECT_ROOT / "outputs" / "figures"
    
    # 1. Carga de Datos
    try:
        df = pd.read_csv(ruta_entrada, encoding="utf-8")
        print(f"[Productos] Datos cargados correctamente. Dimensiones: {df.shape}")
    except Exception as e:
        print(f"[Error] No se pudo leer el archivo de productos: {e}")
        raise e
        
    # 2. Limpieza Inicial
    # Eliminar columna NombreCompleto
    if "NombreCompleto" in df.columns:
        df = df.drop(columns=["NombreCompleto"])
        print("[Productos] Columna 'NombreCompleto' eliminada de forma exitosa.")
    else:
        print("[Advertencia] La columna 'NombreCompleto' no se encontró en el dataset.")
        
    # Conservamos ProductKey intacta tal como se indicó en los requisitos.

    # 3. Generación de Gráfica Pairplot (Matriz de Dispersión)
    # Generar antes de transformar los datos.
    columnas_pairplot = ["StandardCost", "ListPrice", "Margen_Producto", "Rotacion_Stock"]
    
    # Determinar qué columna usar para hue (CategoriaPrincipal, Subcategoria o Color)
    hue_col = None
    for col in ["CategoriaPrincipal", "Subcategoria", "Color"]:
        if col in df.columns:
            hue_col = col
            break
            
    if hue_col:
        columnas_pairplot.append(hue_col)
        
    # Filtrar solo columnas existentes para evitar errores
    columnas_pairplot_validas = [col for col in columnas_pairplot if col in df.columns]
    
    if len(columnas_pairplot_validas) >= 2:
        print(f"[Productos] Generando gráfica de tipo pairplot con hue='{hue_col}'...")
        try:
            ruta_graficos.mkdir(parents=True, exist_ok=True)
            
            # Configurar estilo estético
            sns.set_theme(style="ticks")
            
            # Generar pairplot filtrando el subconjunto de variables
            df_pairplot = df[columnas_pairplot_validas]
            
            g = sns.pairplot(
                df_pairplot,
                hue=hue_col,
                palette="husl",
                diag_kind="kde",
                plot_kws={"alpha": 0.7, "edgecolor": "none", "s": 40}
            )
            
            g.fig.suptitle(f"Matriz de Dispersión (Pairplot) de Productos por {hue_col}", y=1.02, fontsize=14, fontweight="bold")
            
            ruta_pairplot = ruta_graficos / "productos_pairplot_distribucion.png"
            g.savefig(ruta_pairplot, dpi=300, bbox_inches="tight")
            plt.close()
            print(f"[Productos] Gráfica guardada en: {ruta_pairplot}")
        except Exception as e:
            print(f"[Advertencia] No se pudo generar la gráfica pairplot: {e}")
    else:
        print("[Advertencia] No hay suficientes columnas válidas disponibles para generar el pairplot.")

    # 4. Transformación de Variables (Z-Score)
    columnas_zscore = [
        "Peso", "StandardCost", "ListPrice", "Promedio_Stock", "Stock_Minimo",
        "Stock_Maximo", "Total_UnitsIn", "Total_UnitsOut", "Stock_Movimiento",
        "Margen_Producto", "Margen_%", "Rotacion_Stock"
    ]
    print("[Productos] Aplicando estandarización Z-Score...")
    df = aplicar_z_score(df, columnas_zscore)
    
    # 5. Transformación de Variables (One-Hot Encoding)
    columnas_onehot = ["Color", "Tamaño", "Subcategoria", "CategoriaPrincipal"]
    print("[Productos] Aplicando codificación One-Hot...")
    df = aplicar_one_hot_encoding(df, columnas_onehot)
    
    # 6. Guardado
    try:
        guardar_dataset(df, "productos_procesado.csv")
        print("[Productos] Preprocesamiento finalizado con éxito.\n")
    except Exception as e:
        print(f"[Error] Falló el guardado del dataset de productos procesados: {e}")
        raise e

if __name__ == "__main__":
    preprocess_productos()
