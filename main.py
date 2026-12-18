import sys
import subprocess
from pathlib import Path

# Definir la raíz del proyecto (donde se encuentra este script orquestador)
PROJECT_ROOT = Path(__file__).resolve().parent

def ejecutar_script(nombre_script: str, ruta_script: Path):
    """
    Ejecuta un script de Python como un proceso independiente utilizando subprocess.
    Informa del progreso en la consola y maneja errores en caso de fallo.
    """
    print(f"\n>>> [EJECUTANDO] {nombre_script}...")
    print(f"    Ruta: {ruta_script}")
    print("-" * 50)
    
    try:
        # Ejecutar el script usando el mismo intérprete de Python activo
        resultado = subprocess.run(
            [sys.executable, str(ruta_script)],
            cwd=str(PROJECT_ROOT),
            check=True,
            text=True
        )
        print("-" * 50)
        print(f">>> [ÉXITO] {nombre_script} finalizó correctamente.")
    except subprocess.CalledProcessError as e:
        print("-" * 50)
        print(f"ERROR: Falló la ejecución de '{nombre_script}'. Código de retorno: {e.returncode}")
        raise RuntimeError(f"El pipeline se detuvo debido a un fallo en: {nombre_script}") from e

def main():
    print("=" * 60)
    print("INICIANDO ORQUESTACIÓN COMPLETA DEL PIPELINE DE DATOS B2B/B2C")
    print("=" * 60)
    
    # Definición ordenada de los scripts a ejecutar en el pipeline
    pipeline = [
        ("Paso 1: Extracción de Interacciones desde SQL Server", PROJECT_ROOT / "src" / "data" / "extract_interacciones.py"),
        ("Paso 2: Preprocesamiento de Interacciones", PROJECT_ROOT / "src" / "data" / "preprocess_interacciones.py"),
        ("Paso 3: Preprocesamiento de Clientes B2C", PROJECT_ROOT / "src" / "data" / "preprocess_clientes.py"),
        ("Paso 4: Preprocesamiento de Resellers B2B", PROJECT_ROOT / "src" / "data" / "preprocess_resellers.py"),
        ("Paso 5: Preprocesamiento de Productos (Inventario)", PROJECT_ROOT / "src" / "data" / "preprocess_productos.py"),
        ("Paso 6: Generación de Reducción de Dimensionalidad t-SNE", PROJECT_ROOT / "src" / "visualization" / "visualizador_tsne.py")
    ]
    
    try:
        for paso, ruta in pipeline:
            if not ruta.exists():
                raise FileNotFoundError(f"El script no existe en la ruta especificada: {ruta}")
            ejecutar_script(paso, ruta)
            
        print("\n" + "=" * 60)
        print("PIPELINE EJECUTADO Y COMPLETADO CON ÉXITO")
        print("Todas las bases de datos y figuras han sido actualizadas.")
        print("=" * 60)
        
    except Exception as error:
        print("\n" + "!" * 60)
        print(f"CRÍTICO: El pipeline de procesamiento falló.")
        print(f"Detalle del error: {error}")
        print("!" * 60)
        sys.exit(1)

if __name__ == "__main__":
    main()
