import sys
import warnings
from pathlib import Path

# Suprimir advertencia de pandas sobre el uso de conexiones directas de DBAPI2 sin SQLAlchemy
warnings.filterwarnings("ignore", category=UserWarning, message=".*pandas only supports SQLAlchemy connectable.*")

# Definir la raíz del proyecto y agregarla a sys.path para importaciones absolutas
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import pyodbc

def extraer_interacciones():
    """
    Se conecta a la base de datos SQL Server, extrae la matriz de interacciones
    usuario-producto unificando el historial B2C y B2B, y la guarda como CSV.
    """
    print("[Extracción] Iniciando la extracción de la matriz de interacciones...")

    # Configuración de conexión
    server = r".\MULTI"
    database = "AdventureWorksDW2022"

    # Seleccionar controlador de SQL Server de forma dinámica
    drivers = pyodbc.drivers()
    driver = None
    for d in ["ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server", "SQL Server"]:
        if d in drivers:
            driver = d
            break

    if not driver:
        print("[Error] No se encontró un controlador ODBC compatible para SQL Server.")
        print("Controladores disponibles:", drivers)
        return False

    # Construcción de la cadena de conexión
    conn_str = f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};Trusted_Connection=yes;"
    if "ODBC Driver 18" in driver:
        conn_str += "TrustServerCertificate=yes;"

    # Consulta SQL solicitada
    query = """
    SELECT 
        CustomerKey AS UserKey,
        'B2C' AS UserType,
        ProductKey,
        OrderQuantity,
        (SalesAmount - TotalProductCost) AS Margen_Neto
    FROM FactInternetSales
    UNION ALL
    SELECT 
        ResellerKey AS UserKey,
        'B2B' AS UserType,
        ProductKey,
        OrderQuantity,
        (SalesAmount - TotalProductCost) AS Margen_Neto
    FROM FactResellerSales;
    """

    # Conectar y extraer los datos
    try:
        print(f"[Conexión] Conectando a SQL Server ({server}) usando '{driver}'...")
        conn = pyodbc.connect(conn_str)
        print("[Conexión] Conexión establecida exitosamente.")
        
        print("[Extracción] Ejecutando consulta de interacciones en AdventureWorksDW2022...")
        df = pd.read_sql(query, conn)
        conn.close()
        print(f"[Extracción] Datos extraídos correctamente. Dimensiones: {df.shape}")
        
    except pyodbc.Error as e:
        print("\n" + "!" * 60)
        print("[ERROR DE CONEXIÓN / SQL] No se pudo establecer la conexión con la base de datos.")
        print("Por favor, verifica lo siguiente:")
        print(f" 1. Que el servicio de SQL Server para la instancia '{server}' esté iniciado.")
        print(" 2. Que el nombre del servidor sea correcto.")
        print(" 3. Que tengas permisos de Windows para acceder.")
        print(f"Detalle técnico del error: {e}")
        print("!" * 60 + "\n")
        return False
    except Exception as e:
        print(f"[Error Inesperado] Ocurrió un fallo general: {e}")
        return False

    # Guardar el DataFrame
    try:
        ruta_salida = PROJECT_ROOT / "data" / "raw" / "dataset_interacciones.csv"
        # Asegurar que el directorio de destino exista
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"[Almacenamiento] Guardando archivo CSV en: {ruta_salida}")
        df.to_csv(ruta_salida, index=False, encoding="utf-8")
        print("[Almacenamiento] Matriz de interacciones guardada con éxito.")
        return True
    except Exception as e:
        print(f"[Error] No se pudo guardar el archivo CSV: {e}")
        return False

if __name__ == "__main__":
    exito = extraer_interacciones()
    sys.exit(0 if exito else 1)
