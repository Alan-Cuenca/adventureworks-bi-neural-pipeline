import sys
from pathlib import Path

# Definir la raíz del proyecto y agregarla a sys.path para importaciones absolutas
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from src.data.utils import guardar_dataset

def preprocess_interacciones():
    """
    Lee dataset_interacciones.csv, escala la columna 'Margen_Neto' usando MinMaxScaler
    y guarda tanto el scaler (en outputs/models/) como el dataset procesado (en data/processed/).
    """
    print("[Preprocesamiento Interacciones] Iniciando preprocesamiento...")

    # Rutas de entrada y salida
    ruta_entrada = PROJECT_ROOT / "data" / "raw" / "dataset_interacciones.csv"
    ruta_scaler = PROJECT_ROOT / "outputs" / "models" / "target_scaler.pkl"

    # 1. Carga del conjunto de datos
    try:
        if not ruta_entrada.exists():
            raise FileNotFoundError(f"No se encontró el archivo de interacciones en {ruta_entrada}. Por favor ejecuta la extracción primero.")
        
        df = pd.read_csv(ruta_entrada, encoding="utf-8")
        print(f"[Preprocesamiento Interacciones] Dataset cargado. Dimensiones: {df.shape}")
    except Exception as e:
        print(f"[Error] Falló la carga del dataset: {e}")
        return False

    # 2. Escalar la columna Margen_Neto
    try:
        columna_target = "Margen_Neto"
        if columna_target not in df.columns:
            raise KeyError(f"La columna '{columna_target}' no está en el dataset.")

        print(f"[Preprocesamiento Interacciones] Escalando la columna '{columna_target}' entre 0 y 1...")
        
        # Verificar y manejar valores nulos si existieran
        nulos = df[columna_target].isnull().sum()
        if nulos > 0:
            print(f"[Advertencia] Se encontraron {nulos} valores nulos en '{columna_target}'. Imputando con la mediana antes de escalar...")
            mediana = df[columna_target].median()
            df[columna_target] = df[columna_target].fillna(mediana)

        scaler = MinMaxScaler()
        # Ajustar y transformar la columna (MinMaxScaler requiere datos en 2D)
        df[columna_target] = scaler.fit_transform(df[[columna_target]])
        
        print(f"[Preprocesamiento Interacciones] Rango de '{columna_target}' escalado: [{df[columna_target].min()}, {df[columna_target].max()}]")
    except Exception as e:
        print(f"[Error] Falló el escalado del margen neto: {e}")
        return False

    # 3. Guardar el modelo de escalado (MinMaxScaler)
    try:
        ruta_scaler.parent.mkdir(parents=True, exist_ok=True)
        print(f"[Almacenamiento] Guardando modelo del scaler en: {ruta_scaler}")
        joblib.dump(scaler, ruta_scaler)
        print("[Almacenamiento] Modelo del scaler guardado exitosamente.")
    except Exception as e:
        print(f"[Error] Falló el guardado del modelo del scaler: {e}")
        return False

    # 4. Guardar el dataset procesado
    try:
        guardar_dataset(df, "interacciones_procesado.csv")
        print("[Preprocesamiento Interacciones] Preprocesamiento finalizado con éxito.\n")
        return True
    except Exception as e:
        print(f"[Error] Falló el guardado del dataset procesado: {e}")
        return False

if __name__ == "__main__":
    exito = preprocess_interacciones()
    sys.exit(0 if exito else 1)
