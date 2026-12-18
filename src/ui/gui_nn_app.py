import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import os
import sys
import threading
from pathlib import Path
from tensorflow.keras.models import load_model
import joblib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Configurar Paths
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
MODELS_DIR = PROJECT_ROOT / 'outputs' / 'models' / 'neural_nets'
SCALERS_DIR = PROJECT_ROOT / 'outputs' / 'models' / 'scalers'
ML_DATA_DIR = PROJECT_ROOT / 'data' / 'ml_data'
REPORTS_DIR = PROJECT_ROOT / 'outputs' / 'reports'

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SCALER_MAP = {
    'sales': 'scaler_dataset_interacciones_interim.pkl',
    'inventory': 'scaler_dataset_inventario_interim.pkl',
    'logistics': 'scaler_dataset_resellers_interim.pkl',
    'quota': 'scaler_dataset_clientes_interim.pkl'
}

# 1. Diccionario de Mapeo de Modelos (Traducción de Negocio)
MODEL_MAPPING = {
    "Predicción de Ventas Premium (Alta Rentabilidad)": "sales_v2.keras",
    "Análisis de Riesgo: Quiebre de Stock Crítico": "inventory_v2.keras",
    "Control de Logística: Predicción de Envíos Atrasados": "logistics_v2.keras",
    "Evaluación de Recursos Humanos: Cumplimiento de Cuotas": "quota_v2.keras"
}

# 2. Tooltips y Ayudas
TOOLTIPS_MAP = {
    'Monto': 'Ej: 5000 (Transacción en USD)',
    'SalesAmount': 'Ej: 5000 (Monto en USD)',
    'IngresosAnuales': 'Ej: 45000 (Ingreso neto USD)',
    'IngresoAnualEmpresa': 'Ej: 100000 (Ingreso anual USD)',
    'Edad': 'Ej: 35 (Entre 18 y 90 años)',
    'Recencia_Compra': 'Ej: 15 (Días desde la última compra)',
    'Cantidad': 'Ej: 5 (Unidades compradas)',
    'Quantity': 'Ej: 5 (Unidades compradas)',
    'Movimientos_Inventario': 'Ej: 120 (Histórico de movimientos)',
    'Peso': 'Ej: 2.5 (Kg o Libras)',
    'Descuento': 'Ej: 0.15 (Descuento del 15%)',
    'Margen_Porcentual': 'Ej: 0.20 (20% de margen)',
    'Ticket_Promedio': 'Ej: 250 (Gasto por transacción)',
    'rotacion_stock': 'Ej: 2.4 (Veces que rota el inventario)',
    '_id': 'Ej: 1 (ID interno del registro)',
    'FinanceKey': 'Ej: 101 (Código financiero)',
    'Escenario_ScenarioKey': 'Ej: 1 (ID del escenario contable)',
    'Clasificacion_Contable_ParentOrganizationKey': 'Ej: 1 (ID de la org. padre)',
    'OrderNumber': 'Ej: 50001 (Número de orden)',
    'CustomerKey': 'Ej: 11000 (ID del cliente)',
    'ResellerKey': 'Ej: 200 (ID del intermediario)',
    'ProductKey': 'Ej: 310 (ID único del producto)',
    'NombreCompleto': 'Ej: 1 (ID codificado del Nombre)',
    'Tama\ufffdo': 'Ej: 44 (Tamaño del producto)',
    'StandardCost': 'Ej: 120.50 (Costo estándar en USD)',
    'ListPrice': 'Ej: 150.00 (Precio de lista en USD)',
    'Jerarquia_Categoria_Subcategoria': 'Ej: 1 (ID de la subcategoría)',
    'EmpleadoVenta': 'Ej: 275 (ID del empleado)',
    'NombreNegocio': 'Ej: 1 (ID del negocio)',
    'A\ufffdoApertura': 'Ej: 1999 (Año de apertura)',
    'Ubicacion_Territorio': 'Ej: 1 (ID de Territorio)',
    'A\ufffdo': 'Ej: 2012 (Año de la transacción)',
    'Mes': 'Ej: 6 (Mes de la transacción, 1-12)',
    'ProductName': 'Ej: 1 (ID codificado del Producto)',
    'Profit': 'Ej: 150.00 (Ganancia Neta en USD)',
    'Ciudad': 'Ej: 1 (ID codificado de la Ciudad)',
    'es_venta_premium': 'Ej: 1 (1=Sí, 0=No)'
}

# 3. Detección Categórica (Anti-Errores)
CATEGORICAL_PREFIXES = {
    'Clasificacion_Contable_Departamento_': 'Departamento Contable',
    'Color_': 'Color del Producto',
    'Jerarquia_Categoria_CategoriaPrincipal_': 'Categoría Principal',
    'TipoNegocio_': 'Tipo de Negocio',
    'Banco_': 'Entidad Bancaria',
    'Category_': 'Categoría de Producto',
    'G\ufffdero_': 'Género',
    'Género_': 'Género',
    'EstadoCivil_': 'Estado Civil',
    'NivelEducativo_': 'Nivel Educativo',
    'Pa\ufffds_': 'País',
    'País_': 'País',
    'Ubicacion_Territorio_': 'Territorio de Operación',
    'Jerarquia_Categoria_Subcategoria_': 'Subcategoría'
}

# 4. Organización Visual
FRAME_GROUPS = {
    'Métricas Financieras': ['Monto', 'StandardCost', 'ListPrice', 'SalesAmount', 'Profit', 'Descuento', 'Margen_Porcentual', 'Ticket_Promedio', 'IngresoAnualEmpresa', 'IngresosAnuales'],
    'Perfil de Entidad (Cliente/Reseller)': ['Edad', 'Género', 'EstadoCivil', 'NivelEducativo', 'País', 'TipoNegocio', 'Banco', 'Apertura', 'Departamento Contable'],
    'Atributos de Producto / Inventario': ['Tamaño', 'Peso', 'Color del Producto', 'Categoría Principal', 'Categoría de Producto', 'Movimientos_Inventario', 'rotacion_stock', 'Quantity'],
    'Variables Temporales y Comportamiento': ['Recencia_Compra', 'A\ufffdo', 'Mes']
}

class AVPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SuperStore_BI - Motor de Predicción Inteligente")
        self.root.geometry("1300x800")
        self.root.configure(bg="#f4f6f9")
        
        # Estado Interno
        self.current_model = None
        self.current_scaler = None
        self.expected_columns = []
        self.numeric_cols = []
        self.categorical_groups = {} # prefijo -> lista de opciones
        
        self.dynamic_entries = {}
        self.dynamic_combos = {}
        
        self._build_styles()
        self._build_ui()
        self._load_available_models()

    def _build_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#f4f6f9')
        style.configure('TLabelframe', background='#f4f6f9', font=('Segoe UI', 11, 'bold'), foreground='#2c3e50')
        style.configure('TLabelframe.Label', background='#f4f6f9')
        style.configure('TLabel', background='#f4f6f9', font=('Segoe UI', 10), foreground='#34495e')
        style.configure('TButton', font=('Segoe UI', 11, 'bold'), background='#2980b9', foreground='white', padding=6)
        style.map('TButton', background=[('active', '#3498db')])
        
        style.configure('Success.TLabel', font=('Segoe UI', 24, 'bold'), foreground='#27ae60')
        style.configure('Danger.TLabel', font=('Segoe UI', 24, 'bold'), foreground='#e74c3c')
        style.configure('Info.TLabel', font=('Segoe UI', 16), foreground='#7f8c8d')

    def _build_ui(self):
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # ================= PANEL IZQUIERDO =================
        left_panel = ttk.Frame(main_paned, width=700)
        main_paned.add(left_panel, weight=3)

        model_frame = ttk.LabelFrame(left_panel, text=" 1. Configuración de IA de Negocios ")
        model_frame.pack(fill=tk.X, pady=(0, 15), ipady=10)
        
        ttk.Label(model_frame, text="Modelo Analítico a Ejecutar:").pack(anchor=tk.W, padx=15, pady=(10,5))
        
        combo_frame = ttk.Frame(model_frame)
        combo_frame.pack(fill=tk.X, padx=15, pady=5)
        
        self.model_combo = ttk.Combobox(combo_frame, state='readonly', font=('Segoe UI', 11))
        self.model_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.model_combo.bind('<<ComboboxSelected>>', self._on_model_selected)
        
        ttk.Button(combo_frame, text="¿Cómo usar este modelo?", command=self._show_help).pack(side=tk.LEFT, padx=(10, 0))

        self.mode_notebook = ttk.Notebook(left_panel)
        self.mode_notebook.pack(fill=tk.BOTH, expand=True)

        # Tab: Modo Simple
        self.tab_simple = ttk.Frame(self.mode_notebook)
        self.mode_notebook.add(self.tab_simple, text=" 💡 Simulador de Escenarios (What-If) ")
        
        # Scrollable Canvas
        canvas = tk.Canvas(self.tab_simple, bg="#f4f6f9", highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.tab_simple, orient="vertical", command=canvas.yview)
        self.features_frame = ttk.Frame(canvas)

        self.features_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.features_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        scrollbar.pack(side="right", fill="y")
        
        ttk.Button(self.tab_simple, text="✨ Ejecutar Predicción", command=self._predict_simple).pack(side=tk.BOTTOM, fill=tk.X, padx=15, pady=15)

        # Tab: Modo Batch
        self.tab_batch = ttk.Frame(self.mode_notebook)
        self.mode_notebook.add(self.tab_batch, text=" 🗃️ Modo Batch (Análisis de Dataset) ")
        
        ttk.Label(self.tab_batch, text="Sube un archivo Excel/CSV masivo con registros\npara ejecutar predicciones automatizadas.", justify=tk.CENTER, font=('Segoe UI', 11)).pack(pady=40)
        ttk.Button(self.tab_batch, text="📁 Cargar Archivo CSV Raw", command=self._predict_batch).pack(pady=10)
        
        self.batch_status_lbl = ttk.Label(self.tab_batch, text="", foreground="gray", font=('Segoe UI', 10, 'italic'))
        self.batch_status_lbl.pack(pady=10)

        # ================= PANEL DERECHO =================
        self.panel_right = ttk.LabelFrame(main_paned, text=" Dashboard de Resultados ", padding=20)
        main_paned.add(self.panel_right, weight=2)
        
        # 1. KPI Status (Título)
        self.lbl_result_title = ttk.Label(self.panel_right, text="IA Lista para Predicción", font=('Segoe UI', 16, 'bold'), foreground="#7f8c8d")
        self.lbl_result_title.pack(pady=(20, 20))
        
        # 2. Contenedor para el Gráfico Matplotlib
        self.chart_frame = ttk.Frame(self.panel_right)
        self.chart_frame.pack(fill=tk.BOTH, expand=True)
        
        # 3. Contenedor Prescriptivo
        self.prescriptive_frame = ttk.LabelFrame(self.panel_right, text=" Acción Prescriptiva ", padding=15)
        self.prescriptive_frame.pack(fill=tk.X, pady=20, side=tk.BOTTOM)
        
        self.lbl_prescriptive_text = ttk.Label(
            self.prescriptive_frame, 
            text="Esperando predicción para generar sugerencias de negocio...", 
            font=('Segoe UI', 11, 'italic'), 
            wraplength=400,
            justify=tk.LEFT
        )
        self.lbl_prescriptive_text.pack(fill=tk.X)

    def _show_help(self):
        selection = self.model_combo.get()
        if not selection: return
        
        help_win = tk.Toplevel(self.root)
        help_win.title("Guía de Uso del Modelo")
        help_win.geometry("550x350")
        help_win.configure(bg="#f4f6f9")
        
        title_lbl = ttk.Label(help_win, text="¿Qué predice este modelo?", font=('Segoe UI', 12, 'bold'), foreground='#2980b9')
        title_lbl.pack(pady=(15, 5), padx=20, anchor=tk.W)
        
        desc = ""
        ejemplo = ""
        
        if "Ventas" in selection:
            desc = "Evalúa la probabilidad de que una transacción resulte en Alta Rentabilidad."
            ejemplo = "Para Ventas Premium, un margen alto suele estar correlacionado con productos de la categoría Bikes y clientes con ingresos > $80k."
        elif "Stock" in selection or "Quiebre" in selection:
            desc = "Detecta la probabilidad de que el inventario actual de un producto sea insuficiente y termine en quiebre de stock."
            ejemplo = "Para probar un quiebre de stock, simule una alta rotación de inventario con pocos días de lead time o margen bajo."
        elif "Logística" in selection or "Envíos" in selection:
            desc = "Calcula el riesgo de que un envío sufra retrasos logísticos."
            ejemplo = "Para predecir retrasos, asigne un destino internacional (ej. País = Germany) con un peso del producto elevado."
        elif "Cuotas" in selection or "Recursos Humanos" in selection:
            desc = "Predice la probabilidad de que un empleado alcance su cuota de ventas asignada."
            ejemplo = "Para simular cumplimiento, introduzca un volumen alto de transacciones (Ticket Promedio alto) y recencia baja."
            
        ttk.Label(help_win, text=desc, font=('Segoe UI', 10), wraplength=500).pack(pady=0, padx=20, anchor=tk.W)
        
        ttk.Label(help_win, text="Ejemplos de uso:", font=('Segoe UI', 12, 'bold'), foreground='#2980b9').pack(pady=(15, 5), padx=20, anchor=tk.W)
        ttk.Label(help_win, text=ejemplo, font=('Segoe UI', 10, 'italic'), wraplength=500).pack(pady=0, padx=20, anchor=tk.W)
        
        ttk.Button(help_win, text="Entendido", command=help_win.destroy).pack(pady=25)

    def _load_available_models(self):
        available_names = []
        
        # Mostrar estrictamente solo los modelos de negocio mapeados
        # para evitar duplicaciones con versiones anteriores (v1)
        for ui_name, filename in MODEL_MAPPING.items():
            if (MODELS_DIR / filename).exists():
                available_names.append(ui_name)
                    
        self.model_combo['values'] = available_names
        if self.model_combo['values']:
            self.model_combo.current(0)
            self._on_model_selected()

    def _get_base_model_name(self, selection):
        filename = MODEL_MAPPING.get(selection, selection)
        name = filename.replace('.keras', '').replace('_v2', '')
        return name

    def _on_model_selected(self, event=None):
        selection = self.model_combo.get()
        if not selection: return
        
        base_name = self._get_base_model_name(selection)
        scaler_name = MODEL_SCALER_MAP.get(base_name)
        
        scaler_path = SCALERS_DIR / scaler_name if scaler_name else None
        if scaler_path and scaler_path.exists():
            try:
                self.current_scaler = joblib.load(scaler_path)
            except Exception as e:
                messagebox.showerror("Error", f"Fallo al cargar scaler:\n{e}")
                self.current_scaler = None
        else:
            self.current_scaler = None
            
        train_csv_path = ML_DATA_DIR / base_name / 'train.csv'
        if train_csv_path.exists():
            df_cols = pd.read_csv(train_csv_path, nrows=0)
            self.expected_columns = df_cols.columns[:-1].tolist()
        else:
            self.expected_columns = []
            
        self._analyze_columns()
            
        self.lbl_result_title.config(text="Cargando modelo...", foreground="#7f8c8d")
        self.lbl_prescriptive_text.config(text="")
        if hasattr(self, 'fig'):
            plt.clf()
            plt.close(self.fig)
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        self.root.update()
        
        def _load():
            try:
                filename = MODEL_MAPPING.get(selection, selection)
                self.current_model = load_model(MODELS_DIR / filename)
                self.root.after(0, self._build_dynamic_form)
                self.root.after(0, lambda: self.lbl_result_title.config(text="IA Lista para Predicción", foreground="#7f8c8d"))
                self.root.after(0, lambda: self.lbl_prescriptive_text.config(text="Esperando predicción para generar sugerencias de negocio..."))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Fallo en Keras:\n{e}"))
                self.root.after(0, lambda: self.lbl_result_title.config(text="Error de Carga", foreground="#e74c3c"))
                
        threading.Thread(target=_load, daemon=True).start()

    def _analyze_columns(self):
        """Agrupa las columnas entre numéricas y dummies (categóricas), ignorando metadata."""
        self.categorical_groups = {}
        self.numeric_cols = []
        
        EXCLUDED_FIELDS = [
            'CustomerKey', 'ProductKey', 'EmployeeKey', 'ResellerKey', 
            'NombreCompleto', 'ProductName', 'OrderNumber', '_id', 
            'FinanceKey', 'Escenario_ScenarioKey', 'ParentOrganizationKey',
            'NombreNegocio', 'EmpleadoVenta', 'Ciudad', 'Jerarquia_Categoria_Subcategoria',
            'Ubicacion_Territorio'
        ]
        
        for col in self.expected_columns:
            # Excluir llaves y metadatos del UI
            if any(ex in col for ex in EXCLUDED_FIELDS):
                continue
                
            matched_prefix = None
            for pfx in CATEGORICAL_PREFIXES.keys():
                if col.startswith(pfx):
                    matched_prefix = pfx
                    break
                    
            if matched_prefix:
                if matched_prefix not in self.categorical_groups:
                    self.categorical_groups[matched_prefix] = []
                opt = col.replace(matched_prefix, '')
                self.categorical_groups[matched_prefix].append(opt)
            else:
                self.numeric_cols.append(col)

    def _get_frame_for_column(self, col_name_or_prefix, frames_dict):
        """Ubica el grupo lógico de una variable para pintarla en el LabelFrame correcto."""
        for fg, cols in FRAME_GROUPS.items():
            for c in cols:
                if c in col_name_or_prefix:
                    return frames_dict[fg]
        return frames_dict['Otras Variables']

    def _build_dynamic_form(self):
        for widget in self.features_frame.winfo_children():
            widget.destroy()
            
        self.dynamic_entries.clear()
        self.dynamic_combos.clear()
        
        if not self.expected_columns:
            ttk.Label(self.features_frame, text="⚠ No se encontraron features en metadata.").pack(pady=10)
            return
            
        frames = {fg: ttk.LabelFrame(self.features_frame, text=f" {fg} ") for fg in FRAME_GROUPS.keys()}
        frames['Otras Variables'] = ttk.LabelFrame(self.features_frame, text=" Otras Variables ")
        
        # 1. Pintar Numéricas
        for col in self.numeric_cols:
            fr = self._get_frame_for_column(col, frames)
            f = ttk.Frame(fr)
            f.pack(fill=tk.X, pady=6, padx=10)
            
            lbl_f = ttk.Frame(f)
            lbl_f.pack(side=tk.LEFT, fill=tk.Y)
            
            display_col = col.replace('\ufffd', 'ñ')
            ttk.Label(lbl_f, text=display_col, width=28, anchor=tk.E, font=('Segoe UI', 10, 'bold')).pack(anchor=tk.E, padx=(0,10))
            
            tooltip = TOOLTIPS_MAP.get(col)
            if tooltip:
                ttk.Label(lbl_f, text=tooltip, font=('Segoe UI', 8, 'italic'), foreground='#7f8c8d').pack(anchor=tk.E, padx=(0,10))
                
            entry = ttk.Entry(f, width=20, font=('Segoe UI', 10))
            entry.insert(0, "0.0")
            entry.pack(side=tk.LEFT, pady=5)
            self.dynamic_entries[col] = entry

        # 2. Pintar Categóricas (Dummies encapsuladas)
        for pfx, options in self.categorical_groups.items():
            fr_name = CATEGORICAL_PREFIXES[pfx]
            fr = self._get_frame_for_column(fr_name, frames)
            
            f = ttk.Frame(fr)
            f.pack(fill=tk.X, pady=8, padx=10)
            
            ttk.Label(f, text=fr_name, width=28, anchor=tk.E, font=('Segoe UI', 10, 'bold')).pack(side=tk.LEFT, padx=(0,10))
            
            combo = ttk.Combobox(f, state='readonly', width=30, font=('Segoe UI', 10))
            combo['values'] = ['Otro (Base)'] + options
            combo.current(0)
            combo.pack(side=tk.LEFT)
            
            self.dynamic_combos[pfx] = combo

        # 3. Mostrar solo los LabelFrames que no están vacíos
        for fg, fr in frames.items():
            if len(fr.winfo_children()) > 0:
                fr.pack(fill=tk.X, pady=10, padx=10, ipady=5)

    def _predict_simple(self):
        if not self.current_model or not self.expected_columns:
            return
            
        input_data = {}
        
        # 1. Recuperar Numéricos
        for col, entry in self.dynamic_entries.items():
            try:
                input_data[col] = float(entry.get())
            except ValueError:
                messagebox.showerror("Error de Formato", f"El valor en '{col}' debe ser estrictamente numérico.")
                return
                
        # 2. Descodificar Comboboxes a One-Hot Vector
        for pfx, combo in self.dynamic_combos.items():
            selection = combo.get()
            options = self.categorical_groups[pfx]
            for opt in options:
                col_name = pfx + opt
                input_data[col_name] = 1.0 if selection == opt else 0.0
                
        # Validar consistencia
        df_input = pd.DataFrame([input_data])
        for col in self.expected_columns:
            if col not in df_input.columns:
                df_input[col] = 0.0
                
        df_input = df_input[self.expected_columns] # Orden estricto
        
        # 3. Escalado Seguro (Zero-Padding)
        if self.current_scaler:
            cols_to_scale = getattr(self.current_scaler, 'feature_names_in_', None)
            if cols_to_scale is not None:
                temp_df = pd.DataFrame(np.zeros((len(df_input), len(cols_to_scale))), columns=cols_to_scale)
                exist_cols = [c for c in cols_to_scale if c in df_input.columns]
                
                temp_df[exist_cols] = df_input[exist_cols].values
                scaled_temp = self.current_scaler.transform(temp_df)
                scaled_temp_df = pd.DataFrame(scaled_temp, columns=cols_to_scale)
                
                df_input[exist_cols] = scaled_temp_df[exist_cols].values
        
        # 4. Inferencia
        X = df_input.values
        prob = self.current_model.predict(X, verbose=0)[0][0]
        self._update_results_ui(prob)

    def _update_results_ui(self, prob):
        prob_pct = prob * 100
        
        selection = self.model_combo.get()
        model_name = MODEL_MAPPING.get(selection, '').lower()
        is_positive = prob > 0.5
        
        kpi_color = "#2ecc71" if is_positive else "#e74c3c"
        
        kpi_text = ""
        action_text = ""
        
        if 'sales' in model_name:
            if is_positive:
                kpi_text = "📈 VENTA PREMIUM DETECTADA"
                action_text = "Alta probabilidad de rentabilidad. Sugerencia: Priorizar este cliente en la próxima campaña de marketing."
            else:
                kpi_text = "📉 VENTA ESTÁNDAR"
                action_text = "Probabilidad de rentabilidad estándar. Sugerencia: No ofrecer descuentos máximos para proteger márgenes."
        elif 'inventory' in model_name:
            if is_positive:
                kpi_text = "⚠️ RIESGO DE QUIEBRE STOCK"
                action_text = "Alerta de quiebre de stock. Sugerencia: Solicitar reabastecimiento inmediato al proveedor."
            else:
                kpi_text = "✅ STOCK SALUDABLE"
                action_text = "Inventario saludable. Sugerencia: Mantener rotación actual."
        elif 'logistics' in model_name:
            if is_positive:
                kpi_text = "⚠️ ALERTA DE RETRASO LOGÍSTICO"
                action_text = "Alta probabilidad de retraso. Sugerencia: Alertar al cliente proactivamente y cambiar transportista."
            else:
                kpi_text = "🚚 ENVÍO EN TIEMPO ÓPTIMO"
                action_text = "Envío sin retrasos previstos. Sugerencia: Proceder con flujo estándar."
        elif 'quota' in model_name:
            if is_positive:
                kpi_text = "🏆 CUMPLIMIENTO DE CUOTA PROBABLE"
                action_text = "Probabilidad de cumplimiento alta. Sugerencia: Candidato elegible a bono de ventas."
            else:
                kpi_text = "📉 ALERTA DE RENDIMIENTO"
                action_text = "Probabilidad de cumplimiento baja. Sugerencia: Asignar soporte comercial adicional o capacitación en producto."
        else:
            kpi_text = "PREDICCIÓN COMPLETADA"
            action_text = "Acción: Revisar dashboard para insights."

        # Update UI
        self.lbl_result_title.config(text=kpi_text, foreground=kpi_color)
        self.lbl_prescriptive_text.config(text=action_text)
        
        self._draw_donut_chart(prob_pct, kpi_color)

    def _draw_donut_chart(self, prob_pct, color):
        # Limpiar gráfico anterior para evitar memory leaks
        if hasattr(self, 'fig'):
            plt.clf()
            plt.close(self.fig)
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
            
        self.fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
        self.fig.patch.set_facecolor('#f4f6f9')
        
        # Data
        sizes = [prob_pct, max(0, 100 - prob_pct)]
        colors = [color, '#e0e0e0']
        
        # Draw Pie
        wedges, _ = ax.pie(sizes, colors=colors, startangle=90, counterclock=False,
                           wedgeprops=dict(width=0.3, edgecolor='white'))
                           
        # Draw Circle in Center (Donut effect)
        center_circle = plt.Circle((0,0), 0.70, fc='#f4f6f9')
        ax.add_artist(center_circle)
        
        # Add Percentage Text
        ax.text(0, 0.15, f"{prob_pct:.0f}%", ha='center', va='center', fontsize=28, fontweight='bold', color='#2c3e50')
        ax.text(0, -0.15, "CONFIDENCIA", ha='center', va='center', fontsize=10, fontweight='bold', color='#7f8c8d')
        
        ax.axis('equal')
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(self.fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _predict_batch(self):
        if not self.current_model or not self.expected_columns:
            return
            
        file_path = filedialog.askopenfilename(
            title="Seleccionar CSV para Batch",
            filetypes=(("Archivos CSV", "*.csv"), ("Todos", "*.*"))
        )
        if not file_path: return
        
        self.batch_status_lbl.config(text="⏳ Evaluando registros matemáticos...", foreground="#f39c12")
        self.root.update()
        
        def _process():
            try:
                df_raw = pd.read_csv(file_path)
                df_predict = df_raw.copy()
                
                # Validación permisiva (rellenamos dummies ausentes con 0)
                for col in self.expected_columns:
                    if col not in df_predict.columns:
                        df_predict[col] = 0.0
                        
                if self.current_scaler:
                    cols_to_scale = getattr(self.current_scaler, 'feature_names_in_', None)
                    if cols_to_scale is not None:
                        temp_df = pd.DataFrame(np.zeros((len(df_predict), len(cols_to_scale))), columns=cols_to_scale)
                        exist_cols = [c for c in cols_to_scale if c in df_predict.columns]
                        temp_df[exist_cols] = df_predict[exist_cols].values
                        
                        scaled_temp = self.current_scaler.transform(temp_df)
                        scaled_temp_df = pd.DataFrame(scaled_temp, columns=cols_to_scale)
                        
                        df_predict[exist_cols] = scaled_temp_df[exist_cols].values
                        
                X = df_predict[self.expected_columns].values
                probs = self.current_model.predict(X, verbose=0).flatten()
                
                df_raw['Probabilidad_IA'] = probs
                df_raw['Prediccion_Clase'] = (probs > 0.5).astype(int)
                
                base_name = self._get_base_model_name(self.model_combo.get())
                out_name = f"batch_predictions_{base_name}.csv"
                out_path = REPORTS_DIR / out_name
                df_raw.to_csv(out_path, index=False)
                
                self.root.after(0, lambda: messagebox.showinfo("Operación Exitosa", f"Proceso Batch Terminado.\n\nSe exportó el reporte a:\noutputs/reports/{out_name}"))
                self.root.after(0, lambda: self.batch_status_lbl.config(text="✅ Reporte Empresarial Generado Exitosamente", foreground="#27ae60"))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error en Batch", str(e)))
                self.root.after(0, lambda: self.batch_status_lbl.config(text="❌ Falla de Integridad en CSV.", foreground="#e74c3c"))
                
        threading.Thread(target=_process, daemon=True).start()

if __name__ == "__main__":
    root = tk.Tk()
    app = AVPredictorApp(root)
    root.mainloop()
