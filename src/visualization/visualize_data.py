import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os

# Asegurar importabilidad de los módulos
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.data.pipeline_manager import PATHS

def ensure_figures_dir():
    figures_dir = PROJECT_ROOT / 'outputs' / 'reports' / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir

def visualize_distributions():
    figures_dir = ensure_figures_dir()
    
    # Intentar cargar ventas de interim y processed para comparar
    interim_sales = PATHS['interim'] / 'dataset_clientes_interim.csv'
    processed_sales = PATHS['processed'] / 'dataset_clientes_procesado.csv'
    
    if not interim_sales.exists() or not processed_sales.exists():
        print("[!] No se encontraron los datasets de clientes para visualización.")
        return
        
    df_raw = pd.read_csv(interim_sales)
    df_proc = pd.read_csv(processed_sales)
    
    # Seleccionar algunas columnas numéricas para comparar
    cols_to_plot = ['SalesAmount', 'Profit', 'Edad', 'IngresosAnuales']
    cols_exist = [c for c in cols_to_plot if c in df_raw.columns and c in df_proc.columns]
    
    if not cols_exist:
        return
        
    print("--- Generando Gráficos de Densidad (KDE) ---")
    fig, axes = plt.subplots(len(cols_exist), 2, figsize=(15, 5*len(cols_exist)))
    
    for i, col in enumerate(cols_exist):
        # Raw Data Plot
        sns.kdeplot(data=df_raw, x=col, ax=axes[i, 0], fill=True, color='crimson')
        axes[i, 0].set_title(f'Distribución Original: {col}')
        
        # Processed Data Plot (StandardScaler applied)
        sns.kdeplot(data=df_proc, x=col, ax=axes[i, 1], fill=True, color='dodgerblue')
        axes[i, 1].set_title(f'Distribución Normalizada: {col} (Z-Score)')
        
    plt.tight_layout()
    plt.savefig(figures_dir / 'kde_normalization_comparison.png')
    plt.close()
    print(f"  -> Guardado: {figures_dir / 'kde_normalization_comparison.png'}")
    
def visualize_pairplot():
    figures_dir = ensure_figures_dir()
    processed_sales = PATHS['processed'] / 'dataset_clientes_procesado.csv'
    
    if not processed_sales.exists():
        return
        
    df = pd.read_csv(processed_sales)
    
    # Tomar una muestra si el dataset es muy grande para Pairplot
    if len(df) > 1000:
        df = df.sample(1000, random_state=42)
        
    cols = ['SalesAmount', 'Profit', 'IngresosAnuales', 'es_venta_premium']
    cols_exist = [c for c in cols if c in df.columns]
    
    if len(cols_exist) >= 3 and 'es_venta_premium' in cols_exist:
        print("--- Generando Pairplot para Clusters ---")
        sns.pairplot(df[cols_exist], hue='es_venta_premium', palette='husl', markers=["o", "s"])
        plt.savefig(figures_dir / 'sales_clusters_pairplot.png')
        plt.close()
        print(f"  -> Guardado: {figures_dir / 'sales_clusters_pairplot.png'}")

def main():
    print("="*60)
    print("INICIANDO GENERACIÓN DE REPORTES VISUALES")
    print("="*60)
    
    visualize_distributions()
    visualize_pairplot()
    
    print("="*60)
    print("VISUALIZACIÓN COMPLETADA EXITOSAMENTE")
    print("="*60)

if __name__ == '__main__':
    main()
