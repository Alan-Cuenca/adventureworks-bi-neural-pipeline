from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.metrics import Recall

def build_model(hp, input_dim):
    """
    Construye y compila un modelo Sequential dinámico usando KerasTuner
    para el proyecto de clasificación binaria.
    """
    model = Sequential()
    
    # Capa de entrada explícita
    model.add(Input(shape=(input_dim,)))
    
    # Capa oculta inicial
    model.add(Dense(
        units=hp.Int('units_input', min_value=32, max_value=256, step=32), 
        activation='relu'
    ))
    model.add(Dropout(0.3))
    
    # Capas ocultas dinámicas (entre 1 y 3 capas extra)
    for i in range(hp.Int('num_layers', 1, 3)):
        model.add(Dense(
            units=hp.Int(f'units_{i}', min_value=32, max_value=256, step=32),
            activation='relu'
        ))
        model.add(Dropout(0.2))
        
    # Capa de salida
    model.add(Dense(1, activation='sigmoid'))
    
    # Compilación: Maximizaremos el Recall
    model.compile(
        optimizer='adam', 
        loss='binary_crossentropy', 
        metrics=['accuracy', Recall(name='recall')]
    )
    
    return model
