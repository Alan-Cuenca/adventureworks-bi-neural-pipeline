import pandas as pd
import json
import os
import os
import sys
import tempfile
from pathlib import Path
from sklearn.metrics import accuracy_score, recall_score
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
import keras_tuner as kt

# Asegurar importabilidad de los módulos
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR.parent.parent))

from src.data.pipeline_manager import PATHS
from src.models.model_factory import build_model

def entrenar_evaluar(folder_path, model_name):
    train_file = folder_path / 'train.csv'
    test_file = folder_path / 'test.csv'
    
    if not train_file.exists() or not test_file.exists():
        print(f"  [!] Saltando {model_name}: No se encontraron datos de entrenamiento/prueba.")
        return
        
    # 1. Carga de datos
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    
    if train_df.empty:
        print(f"  [!] Saltando {model_name}: El dataset está vacío.")
        return
        
    # Extracción dinámica de la columna objetivo (Target)
    target_cols = [col for col in train_df.columns if col.startswith('es_')]
    if target_cols:
        target_col = target_cols[0]
    else:
        target_col = train_df.columns[-1]
        
    X_train = train_df.drop(columns=[target_col]).values
    y_train = train_df[target_col].values
    
    X_test = test_df.drop(columns=[target_col]).values
    y_test = test_df[target_col].values
    
    # Asegurar que el target sea binario
    import numpy as np
    from sklearn.preprocessing import LabelEncoder
    
    unique_vals = np.unique(y_train)
    if len(unique_vals) > 2:
        print(f"  [!] Convirtiendo target continuo '{target_col}' a binario (mayor que la mediana)")
        mediana = np.median(y_train)
        y_train = (y_train > mediana).astype(int)
        y_test = (y_test > mediana).astype(int)
    else:
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_test = le.transform(y_test)
        
    # 2. Aplicar SMOTE solo al conjunto de entrenamiento
    print("  -> Aplicando SMOTE para balanceo sintético de clases...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # 3. KerasTuner: Búsqueda de Hiperparámetros
    input_dim = X_train_res.shape[1]
    print(f"\n--- Optimizando Modelo: {model_name.upper()} (KerasTuner) ---")
    print(f"  Dimensiones de entrada: {input_dim} features. Datos balanceados: {X_train_res.shape[0]} muestras.")
    
    # Usar carpeta temporal del sistema para evadir bugs de TensorFlow con tildes (É) en Windows
    kt_dir = Path(tempfile.gettempdir()) / 'kt_search'
    kt_dir.mkdir(parents=True, exist_ok=True)
    
    tuner = kt.Hyperband(
        hypermodel=lambda hp: build_model(hp, input_dim),
        objective=kt.Objective('val_recall', direction='max'),
        max_epochs=20,
        factor=3,
        directory=str(kt_dir),
        project_name=f'kt_search_{model_name}',
        overwrite=True
    )
    
    early_stop = EarlyStopping(
        monitor='val_recall',
        mode='max',
        patience=5,
        restore_best_weights=True
    )
    
    # Iniciar búsqueda
    tuner.search(
        X_train_res, y_train_res,
        epochs=20,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Obtener el mejor modelo
    best_model = tuner.get_best_models(num_models=1)[0]
    
    # 4. Exportación (.keras) versión v2
    model_save_path = PATHS['neural_nets'] / f"{model_name}_v2.keras"
    best_model.save(model_save_path)
    
    # 5. Evaluación (Testing) usando el mejor modelo
    y_pred_prob = best_model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred, zero_division=0)
    
    metrics = {
        'model': model_name,
        'accuracy': float(acc),
        'recall': float(rec)
    }
    
    metrics_file = PATHS['neural_nets'].parent / f"metrics_{model_name}.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Reporte Final Solicitado
    print(f"-> Modelo {model_name} entrenado y exportado.")
    print(f"-> Accuracy en test: {acc:.4f} | Recall: {rec:.4f}")

def main():
    print("="*60)
    print("INICIANDO FÁBRICA DE ENTRENAMIENTO DE MODELOS NEURONALES")
    print("="*60)
    
    modelos = {
        'ml_data_sales': 'sales',
        'ml_data_inventory': 'inventory',
        'ml_data_logistics': 'logistics',
        'ml_data_quota': 'quota'
    }
    
    for key, model_name in modelos.items():
        folder_path = PATHS[key]
        entrenar_evaluar(folder_path, model_name)
        
if __name__ == '__main__':
    main()
