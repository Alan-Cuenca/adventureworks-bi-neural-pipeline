import warnings
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Definir dinámicamente la raíz del proyecto calculándola desde la ubicación de este script
# src/data/utils.py -> parent is src/data -> parent.parent is src -> parent.parent.parent is project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def aplicar_z_score(df: pd.DataFrame, columnas_numericas: list) -> pd.DataFrame:
    """
    Estandariza las columnas numéricas indicadas de un DataFrame para que tengan
    media 0 y desviación estándar 1 utilizando StandardScaler.
    """
    df_copia = df.copy()
    columnas_validas = []
    
    for col in columnas_numericas:
        if col not in df_copia.columns:
            warnings.warn(f"La columna '{col}' no existe en el DataFrame. Se omitirá del escalado Z-Score.")
        else:
            columnas_validas.append(col)
            
    if not columnas_validas:
        return df_copia

    try:
        # Imputar valores nulos con la media de cada columna antes del ajuste para evitar errores
        for col in columnas_validas:
            if df_copia[col].isnull().any():
                media = df_copia[col].mean()
                df_copia[col] = df_copia[col].fillna(media)
                
        scaler = StandardScaler()
        df_copia[columnas_validas] = scaler.fit_transform(df_copia[columnas_validas])
    except Exception as e:
        print(f"[Error] Falló la estandarización Z-Score: {e}")
        raise e

    return df_copia


def aplicar_one_hot_encoding(df: pd.DataFrame, columnas_categoricas: list) -> pd.DataFrame:
    """
    Convierte variables categóricas en representaciones numéricas binarias (One-Hot),
    asegurando que los valores resultantes sean de tipo entero (0 y 1).
    """
    df_copia = df.copy()
    columnas_validas = []
    
    for col in columnas_categoricas:
        if col not in df_copia.columns:
            warnings.warn(f"La columna categórica '{col}' no existe en el DataFrame. Se omitirá de la codificación.")
        else:
            columnas_validas.append(col)
            if df_copia[col].isnull().any():
                df_copia[col] = df_copia[col].fillna("Desconocido")

    if not columnas_validas:
        return df_copia

    try:
        df_copia = pd.get_dummies(df_copia, columns=columnas_validas, dtype=int)
    except Exception as e:
        print(f"[Error] Falló la codificación One-Hot: {e}")
        raise e

    return df_copia


def generar_graficos_distribucion(df: pd.DataFrame, columna: str, ruta_salida: Path = None) -> None:
    """
    Genera automáticamente una visualización doble (Histograma con KDE + Boxplot)
    y la guarda en la ruta especificada.
    """
    if columna not in df.columns:
        warnings.warn(f"La columna '{columna}' no existe en el DataFrame. No se generará el gráfico.")
        return

    if ruta_salida is None:
        ruta_salida = PROJECT_ROOT / "outputs" / "figures"
    else:
        ruta_salida = Path(ruta_salida)

    try:
        ruta_salida.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Subplot 1
        sns.histplot(data=df, x=columna, kde=True, ax=axes[0], color="#2b7bba", edgecolor="white")
        axes[0].set_title(f"Distribución de {columna} (Histograma)", fontsize=12, fontweight='bold', pad=10)
        axes[0].set_xlabel(columna, fontsize=10)
        axes[0].set_ylabel("Frecuencia", fontsize=10)
        
        # Subplot 2
        sns.boxplot(data=df, x=columna, ax=axes[1], color="#4ca6a4", width=0.4)
        axes[1].set_title(f"Distribución de {columna} (Boxplot)", fontsize=12, fontweight='bold', pad=10)
        axes[1].set_xlabel(columna, fontsize=10)
        
        plt.suptitle(f"Análisis de Distribución y Outliers: {columna}", fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        columna_sanitizada = columna.replace("%", "pct").replace(" ", "_").lower()
        ruta_archivo = ruta_salida / f"{columna_sanitizada}_distribucion.png"
        
        plt.savefig(ruta_archivo, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[Graficado] Imagen guardada en: {ruta_archivo}")
        
    except Exception as e:
        print(f"[Error] No se pudo generar la gráfica de distribución para '{columna}': {e}")


def guardar_dataset(df: pd.DataFrame, nombre_archivo: str, ruta_salida: Path = None) -> None:
    """
    Guarda el DataFrame procesado en formato CSV sin exportar el índice de Pandas.
    """
    if ruta_salida is None:
        ruta_salida = PROJECT_ROOT / "data" / "processed"
    else:
        ruta_salida = Path(ruta_salida)

    try:
        ruta_salida.mkdir(parents=True, exist_ok=True)
        ruta_completa = ruta_salida / nombre_archivo
        df.to_csv(ruta_completa, index=False, encoding="utf-8")
        print(f"[Almacenamiento] Conjunto de datos guardado exitosamente en: {ruta_completa}")
    except Exception as e:
        print(f"[Error] Falló el guardado del dataset '{nombre_archivo}': {e}")
        raise e
