import pandas as pd
import numpy as np
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, PyMongoError
from pathlib import Path
import sys
import traceback

# Importar el gestor de pipeline
from pipeline_manager import guardar_en_etapa, limpiar_workspace, PATHS

def obtener_datos(db, collection_name, fallback_csv):
    """
    Intenta obtener datos de MongoDB. Si falla o la colección está vacía, lee del CSV de fallback en raw.
    Retorna (datos_crudos, es_plano_csv)
    """
    datos = []
    usar_fallback = False
    
    if db is not None:
        try:
            print(f"  -> Consultando colección '{collection_name}' en MongoDB...")
            collection = db[collection_name]
            datos = list(collection.find())
            if not datos:
                print(f"  -> Colección '{collection_name}' vacía en MongoDB. Buscando fallback...")
                usar_fallback = True
        except Exception as e:
            print(f"  -> Error al consultar MongoDB: {e}. Buscando fallback...")
            usar_fallback = True
    else:
        usar_fallback = True
        
    if usar_fallback:
        print(f"  -> Intentando leer CSV de fallback: {fallback_csv.name}...")
        try:
            df = pd.read_csv(fallback_csv)
            return df.to_dict('records'), True
        except FileNotFoundError:
            print(f"  [!] Fallback CSV no encontrado: {fallback_csv}. Se saltará este dataset.")
            return [], False
            
    return datos, False

def procesar_ventas_clientes(db):
    print("\n--- Procesando Ventas Clientes (Cliente_360) ---")
    fallback_path = PATHS['raw'] / 'dataset_clientes_final.csv'
    datos, es_plano = obtener_datos(db, 'Cliente_360', fallback_path)
    
    if not datos: return
        
    if es_plano:
        df = pd.DataFrame(datos)
    else:
        meta_cols = [k for k in datos[0].keys() if k not in ['_id', 'Historial_Compras']]
        if 'Historial_Compras' in datos[0] and isinstance(datos[0]['Historial_Compras'], list):
            df = pd.json_normalize(datos, record_path='Historial_Compras', meta=meta_cols, errors='ignore', sep='_')
        else:
            df = pd.json_normalize(datos, sep='_')
            
    if 'Profit' in df.columns and 'SalesAmount' in df.columns:
        df['Profit'] = pd.to_numeric(df['Profit'], errors='coerce').fillna(0)
        df['SalesAmount'] = pd.to_numeric(df['SalesAmount'], errors='coerce').fillna(0)
        df['Margen_Porcentual'] = np.where(df['SalesAmount'] != 0, (df['Profit'] / df['SalesAmount']) * 100, 0)
        df['es_venta_premium'] = np.where(df['Margen_Porcentual'] > 30, 1, 0)
    
    df = df.fillna(0)
    
    # GUARDAR EN INTERIM USANDO PIPELINE MANAGER
    ruta_guardado = guardar_en_etapa(df, 'dataset_clientes_interim.csv', 'interim')
    print(f"  -> [OK] Guardado en Interim: {Path(ruta_guardado).name} ({len(df)} filas)")

def procesar_inventario_productos(db):
    print("\n--- Procesando Inventario Productos (Producto_Maestro) ---")
    fallback_path = PATHS['raw'] / 'dataset_productos_inventario.csv'
    datos, es_plano = obtener_datos(db, 'Producto_Maestro', fallback_path)
    
    if not datos: return
        
    df = pd.json_normalize(datos, sep='_') if not es_plano else pd.DataFrame(datos)
    
    if '_id' in df.columns: df.drop(columns=['_id'], inplace=True)
    
    col_ventas = next((c for c in df.columns if 'ventas' in c.lower() or 'sales' in c.lower()), None)
    col_stock = next((c for c in df.columns if 'stock' in c.lower() or 'invent' in c.lower()), None)
    
    if col_ventas and col_stock:
        df[col_ventas] = pd.to_numeric(df[col_ventas], errors='coerce').fillna(0)
        df[col_stock] = pd.to_numeric(df[col_stock], errors='coerce').fillna(0)
        df['rotacion_stock'] = np.where(df[col_stock] != 0, df[col_ventas] / df[col_stock], 0)
    else:
        df['rotacion_stock'] = 0
        
    df = df.fillna(0)
    
    # GUARDAR EN INTERIM USANDO PIPELINE MANAGER
    ruta_guardado = guardar_en_etapa(df, 'dataset_inventario_interim.csv', 'interim')
    print(f"  -> [OK] Guardado en Interim: {Path(ruta_guardado).name} ({len(df)} filas)")

def procesar_ventas_resellers(db):
    print("\n--- Procesando Ventas Resellers (Reseller_360) ---")
    fallback_path = PATHS['raw'] / 'dataset_resellers_analisis.csv'
    datos, es_plano = obtener_datos(db, 'Reseller_360', fallback_path)
    
    if not datos: return
        
    if es_plano:
        df = pd.DataFrame(datos)
    else:
        lista_anidada = next((k for k, v in datos[0].items() if isinstance(v, list)), None)
        
        if lista_anidada:
            meta_cols = [k for k in datos[0].keys() if k not in ['_id', lista_anidada]]
            df = pd.json_normalize(datos, record_path=lista_anidada, meta=meta_cols, errors='ignore', sep='_')
        else:
            df = pd.json_normalize(datos, sep='_')
            
    df = df.fillna(0)
    
    # GUARDAR EN INTERIM USANDO PIPELINE MANAGER
    ruta_guardado = guardar_en_etapa(df, 'dataset_resellers_interim.csv', 'interim')
    print(f"  -> [OK] Guardado en Interim: {Path(ruta_guardado).name} ({len(df)} filas)")

def procesar_finanzas(db):
    print("\n--- Procesando Finanzas (Finanzas_Corporativas) ---")
    fallback_path = PATHS['raw'] / 'dataset_interacciones.csv'
    datos, es_plano = obtener_datos(db, 'Finanzas_Corporativas', fallback_path)
    
    if not datos: return
        
    df = pd.json_normalize(datos, sep='_') if not es_plano else pd.DataFrame(datos)
    
    date_cols = [col for col in df.columns if 'fecha' in col.lower() or 'date' in col.lower()]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        df[col] = df[col].fillna(pd.Timestamp('1900-01-01'))
        
    depto_col = next((c for c in df.columns if 'departamento' in c.lower() or 'categoria' in c.lower()), None)
    if depto_col:
        df[depto_col] = df[depto_col].fillna('General')
    else:
        df['Departamento_Clasificado'] = 'General'
        
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        mediana = df[col].median()
        mediana = 0 if pd.isna(mediana) else mediana 
        df[col] = df[col].fillna(mediana)
        
    df = df.fillna('Desconocido')
    
    # GUARDAR EN INTERIM USANDO PIPELINE MANAGER
    ruta_guardado = guardar_en_etapa(df, 'dataset_interacciones_interim.csv', 'interim')
    print(f"  -> [OK] Guardado en Interim: {Path(ruta_guardado).name} ({len(df)} filas)")

def main_etl():
    print("="*60)
    print("INICIANDO PROCESO ETL A INTERIM (PIPELINE MANAGER)")
    print("="*60)
    
    # Limpiar el workspace de ejecuciones anteriores
    print("[INFO] Limpiando archivos CSV anteriores de las carpetas de destino...")
    limpiar_workspace()
    
    db = None
    try:
        client = MongoClient('mongodb://localhost:27017/', serverSelectionTimeoutMS=3000)
        client.admin.command('ping')
        db = client['SuperStore_BI']
        print("[ESTADO] Conexión a MongoDB (SuperStore_BI) establecida.")
    except Exception as e:
        print("[ESTADO] No se detectó MongoDB activo. Se activará el modo FALLBACK (Lectura de CSVs raw).")
        print(f"         Razón: {e}")

    try:
        procesar_ventas_clientes(db)
        procesar_inventario_productos(db)
        procesar_ventas_resellers(db)
        procesar_finanzas(db)
        
        print("\n" + "="*60)
        print("PIPELINE ETL A INTERIM COMPLETADO EXITOSAMENTE")
        print("="*60)
    except Exception as e:
        print(f"\n[ERROR CRÍTICO EN PIPELINE]: Fallo en la ejecución general.")
        print(traceback.format_exc())

if __name__ == '__main__':
    main_etl()
