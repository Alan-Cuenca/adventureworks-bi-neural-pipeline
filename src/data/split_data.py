import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import sys
import shutil

# Importar las rutas centralizadas del pipeline manager
from pipeline_manager import PATHS

def particionar_dataset(file_path, folder_key):
    """
    Lee un archivo procesado, realiza un split estratificado y lo guarda
    en la subcarpeta de ml_data correspondiente como train.csv y test.csv.
    """
    try:
        df = pd.read_csv(file_path)
        
        # Identificar la columna target generada en el paso anterior (empieza con 'es_')
        target_cols = [col for col in df.columns if col.startswith('es_')]
        
        if target_cols:
            target_col = target_cols[0]
            # Limpiar cualquier nulo residual en el target para que stratify no falle
            df = df.dropna(subset=[target_col])
            y_stratify = df[target_col]
        else:
            # Si no hay columna es_, tomamos la última columna (si es binaria) o no estratificamos
            target_col = df.columns[-1]
            if df[target_col].nunique() <= 10: # Asumimos que es categórica
                y_stratify = df[target_col]
            else:
                y_stratify = None

        # Partición Estratificada
        train_df, test_df = train_test_split(
            df, 
            test_size=0.2, 
            random_state=42, # Semilla fija para garantizar idempotencia
            stratify=y_stratify
        )
        
        # Destino y Generación de Archivos
        out_dir = PATHS[folder_key]
        train_df.to_csv(out_dir / 'train.csv', index=False)
        test_df.to_csv(out_dir / 'test.csv', index=False)
        
        # Verificación (Salida requerida en consola)
        print(f"Dataset {file_path.stem} particionado correctamente. Train shape: {train_df.shape}, Test shape: {test_df.shape}")
        
    except Exception as e:
        print(f"Error procesando el split para {file_path.name}: {e}")

def main():
    print("="*60)
    print("INICIANDO CREACIÓN DE SETS DE ENTRENAMIENTO (ML_DATA)")
    print("="*60)
    
    # Asegurar que los directorios existen (sin borrarlos para evitar PermissionError de OneDrive)
    for key in ['ml_data_sales', 'ml_data_inventory', 'ml_data_logistics', 'ml_data_quota']:
        PATHS[key].mkdir(parents=True, exist_ok=True)
    
    archivos_procesados = list(PATHS['processed'].glob("*.csv"))
    
    if not archivos_procesados:
        print(f"No se encontraron datasets en {PATHS['processed']}.")
        return

    # Nos enfocamos solo en los archivos que acabamos de generar en el interim -> procesado
    archivos_validos = [f for f in archivos_procesados if 'dataset_' in f.name]
    if not archivos_validos:
        archivos_validos = archivos_procesados # Fallback

    for file_path in archivos_validos:
        name = file_path.name.lower()
        
        if 'inventario' in name or 'producto' in name:
            folder_key = 'ml_data_inventory'
        elif 'interacciones' in name or 'venta' in name:
            folder_key = 'ml_data_sales'
        elif 'reseller' in name or 'logistica' in name:
            folder_key = 'ml_data_logistics'
        elif 'cliente' in name or 'finanzas' in name or 'cota' in name:
            folder_key = 'ml_data_quota'
        else:
            folder_key = 'ml_data_sales' # default fallback
            
        particionar_dataset(file_path, folder_key)

if __name__ == '__main__':
    main()
