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

def preprocess_resellers():
    """
    Función principal para el procesamiento de los datos de Resellers B2B.
    Realiza limpieza, análisis visual (pairplot), normalización (Z-Score),
    codificación One-Hot y guarda el resultado.
    """
    print("[Resellers B2B] Iniciando preprocesamiento...")
    
    # Ruta del archivo fuente y directorio de gráficos utilizando pathlib
    ruta_entrada = PROJECT_ROOT / "data" / "raw" / "dataset_resellers_analisis.csv"
    ruta_graficos = PROJECT_ROOT / "outputs" / "figures"
    
    # 1. Carga de Datos
    try:
        df = pd.read_csv(ruta_entrada, encoding="utf-8")
        print(f"[Resellers B2B] Datos cargados correctamente. Dimensiones: {df.shape}")
    except Exception as e:
        print(f"[Error] No se pudo leer el archivo de resellers: {e}")
        raise e
        
    # 2. Limpieza Inicial
    # Eliminar columna descriptiva NombreNegocio
    if "NombreNegocio" in df.columns:
        df = df.drop(columns=["NombreNegocio"])
        print("[Resellers B2B] Columna 'NombreNegocio' eliminada de forma exitosa.")
    else:
        print("[Advertencia] La columna 'NombreNegocio' no se encontró en el dataset.")
        
    # Conservamos ResellerKey intacta tal como se indicó en los requisitos.

    # 3. Generación de Gráfica Pairplot (Matriz de Dispersión)
    # Generar antes de transformar los datos.
    columnas_pairplot = ["IngresoAnualEmpresa", "Volumen_Ventas", "Cantidad_Ordenes", "Rentabilidad_Relativa", "TipoNegocio"]
    
    # Filtrar solo columnas existentes para evitar errores
    columnas_pairplot_validas = [col for col in columnas_pairplot if col in df.columns]
    
    if len(columnas_pairplot_validas) >= 2:
        print("[Resellers B2B] Generando gráfica de tipo pairplot...")
        try:
            ruta_graficos.mkdir(parents=True, exist_ok=True)
            
            # Configurar estilo estético
            sns.set_theme(style="ticks")
            
            # Generar pairplot filtrando el subconjunto de variables
            df_pairplot = df[columnas_pairplot_validas]
            
            # Se usa TipoNegocio para colorear las clases (hue)
            hue_param = "TipoNegocio" if "TipoNegocio" in df_pairplot.columns else None
            
            g = sns.pairplot(
                df_pairplot,
                hue=hue_param,
                palette="husl",
                diag_kind="kde",
                plot_kws={"alpha": 0.7, "edgecolor": "none", "s": 40}
            )
            
            g.fig.suptitle("Matriz de Dispersión (Pairplot) de Resellers por Tipo de Negocio", y=1.02, fontsize=14, fontweight="bold")
            
            ruta_pairplot = ruta_graficos / "resellers_pairplot_distribucion.png"
            g.savefig(ruta_pairplot, dpi=300, bbox_inches="tight")
            plt.close()
            print(f"[Resellers B2B] Gráfica guardada en: {ruta_pairplot}")
        except Exception as e:
            print(f"[Advertencia] No se pudo generar la gráfica pairplot: {e}")
    else:
        print("[Advertencia] No hay suficientes columnas válidas disponibles para generar el pairplot.")

    # 4. Transformación de Variables (Z-Score)
    columnas_zscore = [
        "AñoApertura", "IngresoAnualEmpresa", "Volumen_Ventas", "Promedio_Orden",
        "Cantidad_Ordenes", "Descuentos_Totales", "Ordenes_Unicas", "Vendedores_Diferentes",
        "Antigüedad_Años", "Promedio_Descuento_%", "Venta_Neta", "Rentabilidad_Relativa"
    ]
    print("[Resellers B2B] Aplicando estandarización Z-Score...")
    df = aplicar_z_score(df, columnas_zscore)
    
    # 5. Transformación de Variables (One-Hot Encoding)
    columnas_onehot = ["TipoNegocio", "Banco", "Ciudad", "País"]
    print("[Resellers B2B] Aplicando codificación One-Hot...")
    df = aplicar_one_hot_encoding(df, columnas_onehot)
    
    # 6. Guardado
    try:
        guardar_dataset(df, "resellers_procesado.csv")
        print("[Resellers B2B] Preprocesamiento finalizado con éxito.\n")
    except Exception as e:
        print(f"[Error] Falló el guardado del dataset de resellers procesados: {e}")
        raise e

if __name__ == "__main__":
    preprocess_resellers()
