import os
from pathlib import Path
import pandas as pd

# Definición de la estructura de rutas
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

PATHS = {
    'raw': PROJECT_ROOT / 'data' / 'raw',
    'interim': PROJECT_ROOT / 'data' / 'interim',
    'processed': PROJECT_ROOT / 'data' / 'processed',
    'ml_data_sales': PROJECT_ROOT / 'data' / 'ml_data' / 'sales',
    'ml_data_inventory': PROJECT_ROOT / 'data' / 'ml_data' / 'inventory',
    'ml_data_logistics': PROJECT_ROOT / 'data' / 'ml_data' / 'logistics',
    'ml_data_quota': PROJECT_ROOT / 'data' / 'ml_data' / 'quota',
    'scalers': PROJECT_ROOT / 'outputs' / 'models' / 'scalers',
    'neural_nets': PROJECT_ROOT / 'outputs' / 'models' / 'neural_nets'
}

def inicializar_estructura():
    """Crea la estructura de carpetas si no existe."""
    for path in PATHS.values():
        path.mkdir(parents=True, exist_ok=True)

def limpiar_workspace():
    """Elimina automáticamente archivos generados en ejecuciones anteriores para evitar solapamientos."""
    for stage in ['interim', 'processed', 'ml_data_sales', 'ml_data_inventory', 'ml_data_logistics', 'ml_data_quota']:
        path = PATHS[stage]
        if path.exists():
            for file in path.glob('*.csv'):
                try:
                    file.unlink()
                except Exception as e:
                    print(f"[!] No se pudo borrar {file.name}: {e}")

def guardar_en_etapa(df, nombre_archivo, etapa, index=False):
    """
    Guarda un DataFrame en la etapa correspondiente.
    
    Args:
        df (pd.DataFrame): DataFrame a guardar.
        nombre_archivo (str): Nombre del archivo con extensión (ej. 'ventas.csv').
        etapa (str): Nombre de la etapa ('raw', 'interim', 'processed', 'ml_data_sales', etc.).
    """
    if etapa == 'raw':
        raise PermissionError("PROTECCIÓN: No se permite sobrescribir los datos en la carpeta 'raw' (INMUTABLES).")
        
    if etapa not in PATHS:
        raise ValueError(f"Etapa no reconocida. Opciones válidas: {list(PATHS.keys())}")
        
    destino = PATHS[etapa] / nombre_archivo
    df.to_csv(destino, index=index)
    return str(destino)

def cargar_de_etapa(nombre_archivo, etapa):
    """Lee un archivo CSV desde una etapa específica."""
    if etapa not in PATHS:
        raise ValueError(f"Etapa no reconocida. Opciones válidas: {list(PATHS.keys())}")
        
    origen = PATHS[etapa] / nombre_archivo
    if not origen.exists():
        raise FileNotFoundError(f"No se encontró el archivo {nombre_archivo} en la etapa {etapa}.")
        
    return pd.read_csv(origen)

# Al importar, se asegura de que la estructura completa exista
inicializar_estructura()
