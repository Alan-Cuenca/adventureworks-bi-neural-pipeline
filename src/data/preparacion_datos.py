import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import warnings

from pipeline_manager import guardar_en_etapa, PATHS

warnings.filterwarnings('ignore')

def feature_engineering_avanzado(df):
    """Crea nuevas características avanzadas si los datos base existen."""
    # 1. Recencia de Compra
    date_cols = [c for c in df.columns if 'date' in c.lower() or 'fecha' in c.lower()]
    if date_cols:
        col_fecha = date_cols[0]
        # Asegurar que sea datetime
        df[col_fecha] = pd.to_datetime(df[col_fecha], errors='coerce')
        if not df[col_fecha].isna().all():
            fecha_maxima = df[col_fecha].max()
            df['Recencia_Compra'] = (fecha_maxima - df[col_fecha]).dt.days
        # Podemos dropear la fecha o dejarla, pero StandardScaler fallará si hay datetime.
        # Es mejor convertirla a numerico o dropearla. La dejaremos para que se dropee después si es necesario, 
        # pero para evitar errores de escalado:
        df['Año'] = df[col_fecha].dt.year
        df['Mes'] = df[col_fecha].dt.month
        df = df.drop(columns=[col_fecha])

    # 2. Ticket Promedio
    if 'SalesAmount' in df.columns and 'Quantity' in df.columns:
        df['Ticket_Promedio'] = np.where(df['Quantity'] != 0, df['SalesAmount'] / df['Quantity'], 0)
        
    # 3. Ratio Descuento Margen
    if 'Descuento' in df.columns and 'Profit' in df.columns:
        df['Ratio_Descuento_Margen'] = np.where(df['Profit'] != 0, df['Descuento'] / df['Profit'], 0)
        
    return df

def limpiar_nulos(df):
    """Limpia valores nulos antes del procesamiento."""
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median() if not pd.isna(df[col].median()) else 0)
        
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = df[col].fillna('Desconocido')
    return df

def preparar_targets(df, nombre_archivo):
    """
    Crea los targets binarios según el dataset.
    Excluye la columna target original para evitar Data Leakage.
    """
    target_col_creada = None
    
    if 'Margen_Neto' in df.columns:
        mediana = df['Margen_Neto'].median()
        df['es_venta_premium'] = np.where(df['Margen_Neto'] > mediana, 1, 0)
        df = df.drop(columns=['Margen_Neto'])
        target_col_creada = 'es_venta_premium'
        
    elif 'Valor_Vida_Cliente' in df.columns:
        mediana = df['Valor_Vida_Cliente'].median()
        df['es_cliente_valioso'] = np.where(df['Valor_Vida_Cliente'] > mediana, 1, 0)
        df = df.drop(columns=['Valor_Vida_Cliente'])
        target_col_creada = 'es_cliente_valioso'
        
    elif 'Rotacion_Stock' in df.columns:
        mediana = df['Rotacion_Stock'].median()
        df['es_alta_rotacion'] = np.where(df['Rotacion_Stock'] > mediana, 1, 0)
        df = df.drop(columns=['Rotacion_Stock'])
        target_col_creada = 'es_alta_rotacion'
        
    elif 'Rentabilidad_Relativa' in df.columns:
        mediana = df['Rentabilidad_Relativa'].median()
        df['es_altamente_rentable'] = np.where(df['Rentabilidad_Relativa'] > mediana, 1, 0)
        df = df.drop(columns=['Rentabilidad_Relativa'])
        target_col_creada = 'es_altamente_rentable'
        
    return df, target_col_creada

def codificar_categoricos(df):
    """Aplica LabelEncoding o One-Hot Encoding a variables categóricas."""
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    for col in cat_cols:
        if df[col].nunique() < 15:
            df = pd.get_dummies(df, columns=[col], prefix=col, drop_first=True)
            dummy_cols = [c for c in df.columns if c.startswith(f"{col}_")]
            for dc in dummy_cols:
                df[dc] = df[dc].astype(int)
        else:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            
    return df

def normalizar_features(df, file_name, target_col=None):
    """Aplica StandardScaler y excluye el target de la normalización."""
    cols_a_excluir = []
    if target_col:
        cols_a_excluir.append(target_col)
        
    key_cols = [c for c in df.columns if 'key' in c.lower() or 'id' == c.lower()]
    cols_a_excluir.extend(key_cols)

    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in cols_a_excluir]
    
    if num_cols:
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
        
        # GUARDAR SCALER EN PIPELINE MANAGER PATHS
        scaler_file = PATHS['scalers'] / f"scaler_{file_name}.pkl"
        joblib.dump(scaler, scaler_file)
        
    return df

def main_preparacion():
    print("="*60)
    print("INICIANDO PREPARACIÓN DE DATOS - MACHINE LEARNING (PIPELINE)")
    print("="*60)
    
    # Leer de INTERIM
    archivos_interim = list(PATHS['interim'].glob("*.csv"))
    
    if not archivos_interim:
        print(f"No se encontraron CSVs en {PATHS['interim']}")
        return
        
    for file_path in archivos_interim:
        try:
            df = pd.read_csv(file_path)
            df = feature_engineering_avanzado(df)
            df = limpiar_nulos(df)
            df, target_col = preparar_targets(df, file_path.stem)
            df = codificar_categoricos(df)
            df = normalizar_features(df, file_path.stem, target_col)
            
            # GUARDAR EN PROCESSED USANDO PIPELINE MANAGER
            nuevo_nombre = f"{file_path.stem.replace('_interim', '')}_procesado.csv"
            guardar_en_etapa(df, nuevo_nombre, 'processed')
            
            print(f"Dataset {nuevo_nombre} listo para entrenamiento con forma {df.shape}")
            
        except Exception as e:
            print(f"Error procesando {file_path.name}: {e}")

if __name__ == '__main__':
    main_preparacion()
