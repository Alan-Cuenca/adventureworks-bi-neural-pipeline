import sys
from pathlib import Path

# Definir la raíz del proyecto y agregarla a sys.path para importaciones absolutas
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

from src.config import FIGURES_DIR, RAW_DIR

def generar_grafica_tsne(ruta_csv: str, columnas_numericas: list, columna_clase: str, nombre_salida: str):
    """
    Lee un dataset crudo, estandariza las columnas numéricas indicadas,
    aplica t-SNE para reducción de dimensionalidad a 2D y guarda un
    gráfico de dispersión coloreado por la columna de clase.
    """
    print(f"[t-SNE] Procesando archivo: {ruta_csv}...")
    
    # Determinar ruta completa de entrada de forma robusta con pathlib
    path_csv = Path(ruta_csv)
    if path_csv.exists():
        ruta_completa = path_csv
    else:
        ruta_completa = RAW_DIR / ruta_csv
        
    try:
        # 1. Leer el dataset crudo
        df = pd.read_csv(ruta_completa, encoding="utf-8")
        print(f"[t-SNE] Datos cargados correctamente. Dimensiones: {df.shape}")
    except Exception as e:
        print(f"[Error] No se pudo cargar el archivo {ruta_completa}: {e}")
        raise e
        
    # Verificar existencia de columnas
    for col in columnas_numericas + [columna_clase]:
        if col not in df.columns:
            print(f"[Error] La columna '{col}' no existe en el dataset. Columnas disponibles: {df.columns.tolist()}")
            return
            
    try:
        # 2. Extraer subconjunto y eliminar filas con valores nulos
        columnas_seleccionadas = columnas_numericas + [columna_clase]
        df_subset = df[columnas_seleccionadas].dropna().copy()
        
        if df_subset.empty:
            print(f"[Advertencia] El dataset quedó vacío tras eliminar nulos para {ruta_csv}. Se cancela t-SNE.")
            return
            
        print(f"[t-SNE] Filas originales: {df.shape[0]}, Filas válidas (sin nulos): {df_subset.shape[0]}")
        
        # 3. Aplicar StandardScaler (Vital para t-SNE)
        scaler = StandardScaler()
        datos_escalados = scaler.fit_transform(df_subset[columnas_numericas])
        
        # 4. Instanciar y ajustar t-SNE
        print("[t-SNE] Ejecutando reducción de dimensionalidad (esto puede tomar unos segundos)...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        componentes_tsne = tsne.fit_transform(datos_escalados)
        
        # 5. Crear DataFrame temporal con las coordenadas de proyección y la clase
        df_tsne = pd.DataFrame(componentes_tsne, columns=['TSNE1', 'TSNE2'])
        df_tsne[columna_clase] = df_subset[columna_clase].values
        
        # 6. Configurar y generar el gráfico de dispersión
        sns.set_theme(style="whitegrid")
        plt.figure(figsize=(10, 8))
        
        # Graficado
        sns.scatterplot(
            x='TSNE1', 
            y='TSNE2', 
            hue=columna_clase, 
            data=df_tsne,
            palette='Set1', 
            alpha=0.7,
            edgecolor='w',
            s=40
        )
        
        plt.title(f"Visualización t-SNE 2D ({ruta_completa.name})", fontsize=14, fontweight='bold', pad=15)
        plt.xlabel("Dimensión t-SNE 1", fontsize=11)
        plt.ylabel("Dimensión t-SNE 2", fontsize=11)
        plt.legend(title=columna_clase, bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 7. Guardar y liberar memoria
        ruta_salida_dir = FIGURES_DIR
        ruta_salida_dir.mkdir(parents=True, exist_ok=True)
        ruta_archivo_salida = ruta_salida_dir / nombre_salida
        
        plt.savefig(ruta_archivo_salida, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[t-SNE] Gráfica guardada exitosamente en: {ruta_archivo_salida}\n")
        
    except Exception as e:
        print(f"[Error] Falló la ejecución de t-SNE para {ruta_csv}: {e}")
        raise

if __name__ == "__main__":
    # --- Ejecución Principal ---
    print("==================================================")
    # 1. Clientes B2C
    generar_grafica_tsne(
        ruta_csv="dataset_clientes_final.csv",
        columnas_numericas=['Edad', 'IngresosAnuales', 'Total_Ventas', 'Margen_Promedio_%', 'Cantidad_Transacciones'],
        columna_clase="Género",
        nombre_salida="clientes_tsne.png"
    )
    
    # 2. Resellers B2B
    generar_grafica_tsne(
        ruta_csv="dataset_resellers_analisis.csv",
        columnas_numericas=['IngresoAnualEmpresa', 'Volumen_Ventas', 'Cantidad_Ordenes', 'Rentabilidad_Relativa'],
        columna_clase="TipoNegocio",
        nombre_salida="resellers_tsne.png"
    )
    
    # 3. Catálogo de Productos
    generar_grafica_tsne(
        ruta_csv="dataset_productos_inventario.csv",
        columnas_numericas=['StandardCost', 'ListPrice', 'Margen_Producto', 'Rotacion_Stock'],
        columna_clase="CategoriaPrincipal",
        nombre_salida="productos_tsne.png"
    )
    print("==================================================")
