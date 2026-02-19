import customtkinter as ctk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import seaborn as sns
from scipy.signal import savgol_filter
from scipy import stats
import io
import re
from license_manager import check_license

# Configuração de tema
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class ChemometricsApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # ── Verificacao de licenca ──────────────────────────────────
        # Roda antes de qualquer widget. Se nao ativado, encerra.
        if not check_license(self):
            self.destroy()
            return
        # ────────────────────────────────────────────────────────────

        # Configuração da janela principal
        self.title("Análise Quimiométrica - PCA e PLS")
        self.geometry("1400x900")
        
        # Variáveis de dados
        self.X_data = None
        self.y_data = None
        self.X_raw = None
        self.y_raw = None
        self.sample_names = None
        self.variable_names = None
        self.y_name = None
        self.scaler_X = None
        self.scaler_y = None
        self.model = None
        self.model_type = None
        
        # Criar interface
        self.create_widgets()
    def try_extract_y_from_row(self, data: pd.DataFrame):
        """
        Caso exista uma linha do tipo '#C' contendo Y (concentrações por amostra),
        extrai y_raw e reorganiza X para (n_amostras x n_variaveis).

        Retorna True se conseguiu extrair; False se não encontrou o padrão.
        """
        if data is None or data.shape[0] < 2 or data.shape[1] < 2:
            return False

        # Achar a coluna que contém o "rótulo" da linha (geralmente a 1ª coluna)
        label_col = data.columns[0]
        labels = data[label_col].astype(str).str.strip().str.upper()

        # procurar linha "#C" (ou "C", se o arquivo vier sem #)
        idx = labels[labels.isin(["#C", "C"])].index
        if len(idx) == 0:
            return False

        c_idx = idx[0]

        # valores de Y estão nas colunas 2..end
        y_series = data.loc[c_idx, data.columns[1:]]
        y_numeric = pd.to_numeric(y_series, errors="coerce").to_numpy()

        # se quase tudo for NaN, não é linha de Y
        if np.isnan(y_numeric).mean() > 0.5:
            return False

        # amostras são os nomes das colunas (exceto a primeira)
        self.sample_names = data.columns[1:].astype(str).to_numpy()
        self.y_name = "Y_from_row_#C"
        self.y_raw = np.nan_to_num(y_numeric, nan=0.0)

        # X: remove a linha #C, pega linhas restantes, usa colunas 2..end, depois transpõe
        x_df = data.drop(index=c_idx)
        # variável pode ser a primeira coluna (ex.: comprimento de onda)
        self.variable_names = x_df[label_col].astype(str).to_list()

        X = x_df[data.columns[1:]].apply(pd.to_numeric, errors="coerce").to_numpy()
        X = np.nan_to_num(X, nan=0.0)
        self.X_raw = X.T

        return True

    def create_widgets(self):
        # Frame principal dividido em 2 colunas
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # ===== PAINEL ESQUERDO (CONTROLES) =====
        self.left_panel = ctk.CTkScrollableFrame(self, width=330)
        self.left_panel.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        # Título
        title_label = ctk.CTkLabel(
            self.left_panel, 
            text="Análise Quimiométrica",
            font=ctk.CTkFont(size=20, weight="bold"))
        title_label.pack(pady=(20, 10))
        
        # Seção: Carregar Dados
        data_frame = ctk.CTkFrame(self.left_panel)
        data_frame.pack(padx=20, pady=10, fill="x")
        
        ctk.CTkLabel(
            data_frame, 
            text="1. Carregar Dados",
            font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 5))
        
        # Opção 1: Arquivo único
        ctk.CTkLabel(data_frame, text="Arquivo único (X e Y):").pack(pady=(5, 0))
        ctk.CTkButton(
            data_frame,
            text="Selecionar Arquivo Único",
            command=self.load_single_file).pack(pady=5)
        
        # Separador
        ctk.CTkLabel(data_frame, text="OU").pack(pady=5)
        
        # Opção 2: Arquivos separados
        ctk.CTkLabel(data_frame, text="Arquivos separados:").pack(pady=(5, 0))
        ctk.CTkButton(
            data_frame,
            text="Carregar X (Variáveis)",
            command=self.load_X_file).pack(pady=5)
        
        ctk.CTkButton(
            data_frame,
            text="Carregar Y (Resposta)",
            command=self.load_y_file).pack(pady=5)
        
        # Status dos dados
        self.data_status = ctk.CTkLabel(
            data_frame,
            text="Nenhum dado carregado",
            text_color="gray")
        self.data_status.pack(pady=10)
        
        # Seção: Pré-processamento
        preproc_frame = ctk.CTkFrame(self.left_panel)
        preproc_frame.pack(padx=20, pady=10, fill="x")
        
        ctk.CTkLabel(
            preproc_frame,
            text="2. Pré-processamento",
            font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 5))
        
        self.center_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            preproc_frame,
            text="Centrar na média",
            variable=self.center_var).pack(pady=5)
        
        self.scale_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            preproc_frame,
            text="Escalar (autoescala)",
            variable=self.scale_var).pack(pady=5)

        self.snv_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            preproc_frame,
            text="SNV (por linha)",
            variable=self.snv_var).pack(pady=5)

        self.savgol_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            preproc_frame,
            text="Suavização Savitzky-Golay\n(janela=5, grau=2)",
            variable=self.savgol_var).pack(pady=5)

        self.norm_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            preproc_frame,
            text="Normalização (norma L2)",
            variable=self.norm_var).pack(pady=5)
        
        # Seção: Análise
        analysis_frame = ctk.CTkFrame(self.left_panel)
        analysis_frame.pack(padx=20, pady=10, fill="x")
        
        ctk.CTkLabel(
            analysis_frame,
            text="3. Análise",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=(10, 5))
        
        # Escolher tipo de análise
        self.analysis_type = ctk.StringVar(value="PCA")
        ctk.CTkRadioButton(
            analysis_frame,
            text="PCA (Análise de Componentes Principais)",
            variable=self.analysis_type,
            value="PCA").pack(pady=5, anchor="w", padx=10)
        
        ctk.CTkRadioButton(
            analysis_frame,
            text="PLS (Regressão por Mínimos Quadrados Parciais)",
            variable=self.analysis_type,
            value="PLS").pack(pady=5, anchor="w", padx=10)
        
        # Número de componentes
        ctk.CTkLabel(analysis_frame, text="Número de componentes:").pack(pady=(10, 0))
        self.n_components = ctk.CTkSlider(analysis_frame,from_=1,to=10, number_of_steps=9)
        self.n_components.set(2)
        self.n_components.pack(pady=5)
        
        self.n_comp_label = ctk.CTkLabel(analysis_frame, text="2 componentes")
        self.n_comp_label.pack()
        self.n_components.configure(command=self.update_n_comp_label)
        
        # Botão executar
        ctk.CTkButton(
            analysis_frame,
            text="EXECUTAR ANÁLISE",
            command=self.run_analysis,
            font=ctk.CTkFont(size=14, weight="bold"),
            height=40
        ).pack(pady=20)
        
        # Seção: Exportar
        export_frame = ctk.CTkFrame(self.left_panel)
        export_frame.pack(padx=20, pady=10, fill="x")
        
        ctk.CTkLabel(
            export_frame,
            text="4. Exportar Resultados",
            font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 5))
        
        ctk.CTkButton(
            export_frame,
            text="Salvar Scores",
            command=lambda: self.export_results("scores")).pack(pady=5)
        
        ctk.CTkButton(
            export_frame,
            text="Salvar Loadings",
            command=lambda: self.export_results("loadings")).pack(pady=5)
        
        ctk.CTkButton(
            export_frame,
            text="Salvar Gráficos",
            command=lambda: self.export_results("plots")).pack(pady=5)
        
        # ===== PAINEL DIREITO (VISUALIZAÇÃO) =====
        self.right_panel = ctk.CTkFrame(self)
        self.right_panel.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        
        # Abas para diferentes visualizações
        self.tabview = ctk.CTkTabview(self.right_panel)
        self.tabview.pack(fill="both", expand=True, padx=10, pady=10)
        self.tabview.add("Dados")
        self.tabview.add("Espectro Médio")
        self.tabview.add("Scores")
        self.tabview.add("Loadings")
        self.tabview.add("Variância Explicada")
        self.tabview.add("Q/T²")
        self.tabview.add("Predito vs Real")
        self.tabview.add("Estatísticas")
        # Criar áreas de visualização
        self.create_visualization_areas()
    def create_visualization_areas(self):
        """Cria áreas para visualização em cada aba"""
        # Aba Dados — configurar para expandir
        tab_dados = self.tabview.tab("Dados")
        tab_dados.grid_rowconfigure(0, weight=1)
        tab_dados.grid_columnconfigure(0, weight=1)
        self.data_text = ctk.CTkTextbox(tab_dados)
        self.data_text.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # Outras abas terão gráficos matplotlib
        for tab_name in ["Espectro Médio", "Scores", "Loadings", "Variância Explicada", "Q/T²", "Predito vs Real", "Estatísticas"]:
            tab = self.tabview.tab(tab_name)
            tab.grid_rowconfigure(0, weight=1)
            tab.grid_columnconfigure(0, weight=1)
            frame = ctk.CTkFrame(tab)
            frame.grid(row=0, column=0, sticky="nsew")
            frame.grid_rowconfigure(0, weight=1)
            frame.grid_columnconfigure(0, weight=1)
            # Gera nome de atributo seguro: "Q/T²" → "qt2_frame"
            attr_name = tab_name.lower().replace(' ', '_').replace('/', '').replace('²', '2') + "_frame"
            setattr(self, attr_name, frame)
    def _render_figure(self, frame, fig):
        """
        Renderiza uma Figure matplotlib dentro de um CTkFrame de forma robusta.
        - Destrói widgets filhos anteriores e fecha figures antigas.
        - Forca update_idletasks para que o frame ja tenha dimensoes reais.
        - Usa grid com sticky=nsew para preencher o frame completamente.
        """
        if hasattr(frame, "_mpl_fig") and frame._mpl_fig is not None:
            plt.close(frame._mpl_fig)
        for widget in frame.winfo_children():
            widget.destroy()
        frame.update_idletasks()
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw_idle()
        widget = canvas.get_tk_widget()
        widget.grid(row=0, column=0, sticky="nsew")
        frame._mpl_fig = fig

    def update_n_comp_label(self, value):
        """Atualiza o label do número de componentes"""
        n = int(value)
        self.n_comp_label.configure(text=f"{n} componente{'s' if n > 1 else ''}")
    def try_extract_y_from_row_anywhere(self, df: pd.DataFrame) -> bool:
        """
        Procura uma célula '#C' em qualquer linha da 1ª coluna (coluna A).
        Interpreta a linha do '#C' como Y (concentrações por amostra).
        Assume que as colunas B..end representam amostras (ou valores por amostra).
        """
        if df is None or df.shape[0] < 2 or df.shape[1] < 2:
            return False
        # primeira coluna (A)
        col0 = df.iloc[:, 0].astype(str)
        # normalização forte: remove espaços, tabs, caracteres invisíveis
        col0_norm = (
            col0.str.replace("\u00A0", " ", regex=False)  # nbsp
                .str.strip()
                .str.upper()
        )
        # acha a linha que contém "#C"
        rows_c = np.where(col0_norm.values == "#C")[0]
        if len(rows_c) == 0:
            return False
        rC = rows_c[0]
        # Y está na mesma linha do #C, colunas B..end
        y_series = df.iloc[rC, 1:]
        y = pd.to_numeric(y_series, errors="coerce").to_numpy()
        # valida se é majoritariamente numérico
        if np.isnan(y).mean() > 0.5:
            return False
        y = np.nan_to_num(y, nan=0.0)
        # tenta obter nomes das amostras:
        # 1) se existir uma linha "#R" na coluna A, usa como nomes das colunas B..end
        rows_r = np.where(col0_norm.values == "#R")[0]
        if len(rows_r) > 0:
            rR = rows_r[0]
            sample_names = df.iloc[rR, 1:].astype(str).to_numpy()
            drop_rows = {rC, rR}
        else:
            # 2) senão, tenta usar a linha acima do #C (muito comum quando #C está em A2)
            #    se ela tiver textos não-numéricos, ela é um bom header de amostras.
            if rC - 1 >= 0:
                above = df.iloc[rC - 1, 1:].astype(str).to_numpy()
                # heurística: se mais da metade NÃO for numérico -> assume nomes de amostra
                above_num = pd.to_numeric(pd.Series(above), errors="coerce")
                if above_num.isna().mean() > 0.5:
                    sample_names = above
                    drop_rows = {rC, rC - 1}
                else:
                    sample_names = np.array([f"Sample_{i+1}" for i in range(df.shape[1]-1)], dtype=str)
                    drop_rows = {rC}
            else:
                sample_names = np.array([f"Sample_{i+1}" for i in range(df.shape[1]-1)], dtype=str)
                drop_rows = {rC}
        # X: remove linhas especiais (linha #C e talvez header acima)
        x_df = df.drop(index=list(drop_rows))
        # variável (wavelength etc.) costuma estar na coluna A
        variable_names = x_df.iloc[:, 0].astype(str).to_list()
        # dados de X = colunas B..end
        X = x_df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy()
        X = np.nan_to_num(X, nan=0.0)
        # normal: linhas = variáveis, colunas = amostras -> transpõe
        X = X.T
        # consistência
        if X.shape[0] != len(y):
            return False
        self.X_raw = X
        self.y_raw = y
        self.sample_names = sample_names
        self.variable_names = variable_names
        self.y_name = "Y_from_row_#C"

        return True
    def fix_table_if_has_C_R(self, raw: pd.DataFrame):
        
        if raw is None or raw.shape[0] < 3 or raw.shape[1] < 2:
            return raw, False

        col0 = raw.iloc[:, 0].astype(str).str.replace("\u00A0"," ", regex=False).str.strip().str.upper()
        # acha linha #C e #R em QUALQUER posição da coluna A (ex.: A2)
        idxC = np.where(col0.values == "#C")[0]
        idxR = np.where(col0.values == "#R")[0]
        if len(idxC) == 0:
            return raw, False
        rC = idxC[0]
        header = raw.iloc[rC, :].tolist()          # inclui '#C' na primeira célula
        colnames = [str(x).strip() for x in header[1:]]  # ignora a célula '#C'
        # remove linhas especiais (#C e opcionalmente #R)
        drop_rows = [rC]
        sample_names = None
        if len(idxR) > 0:
            rR = idxR[0]
            sample_names = raw.iloc[rR, 1:].astype(str).str.strip().tolist()
            drop_rows.append(rR)
        data = raw.drop(index=drop_rows).copy()
        # mantém só as colunas B..end como dados (col A era marcador)
        data = data.iloc[:, 1:]
        data.columns = colnames
        # converte tudo para numérico
        data = data.apply(pd.to_numeric, errors="coerce").fillna(0)
        # se #R existir e bater o tamanho, usa como nomes das linhas
        if sample_names is not None and len(sample_names) == len(data):
            data.index = sample_names
        else:
            data.index = [f"Sample_{i+1}" for i in range(len(data))]
        return data, True
    def convert_DAT_to_dataframe(self, filepath):
        """
        Lê DAT quimiométrico estilo #C/#R e retorna DataFrame correto.
        """
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        # acha linhas especiais
        line_C = next((l for l in lines if l.startswith("#C")), None)
        line_R = next((l for l in lines if l.startswith("#R")), None)
        if line_C is None:
            raise RuntimeError("Arquivo DAT não possui linha #C.")
        # nomes das colunas
        cols = line_C.split("\t")[1:]  # ignora '#C'
        # nomes das amostras
        if line_R:
            samples = line_R.split("\t")[1:]
        else:
            samples = None
        # dados começam após #R
        start_idx = lines.index(line_R) + 1 if line_R else lines.index(line_C) + 1
        data_lines = lines[start_idx:]
        matrix = []
        for l in data_lines:
            vals = [float(v) for v in l.split("\t") if v]
            matrix.append(vals)
        df = pd.DataFrame(matrix, columns=cols)
        if samples and len(samples) == len(df):
            df.index = samples

        return df
    def load_single_file(self):
        filepath = filedialog.askopenfilename(
            title="Selecionar arquivo",
            filetypes=[
                ("Todos os formatos", "*.xlsx *.xls *.csv *.txt *.tsv *.dat *.DAT"),
                ("Excel", "*.xlsx *.xls"),
                ("Texto (CSV/TXT/TSV)", "*.csv *.txt *.tsv"),
                ("DAT", "*.dat *.DAT"),
            ],
        )
        if not filepath:
            return
        def read_text_auto(path, header="infer"):
            # autodetecta separador (vírgula, tab, ponto-e-vírgula, espaço)
            return pd.read_csv(path, sep=None, engine="python", header=header)
        try:
            f = filepath.lower()
            data = None
            data_raw = None
            # =========================
            # 1) LEITURA DO ARQUIVO
            # =========================
            if f.endswith(".dat"):
                # ✅ DAT quimiométrico: #C = header, #R = nomes de amostras (se existir)
                data = self.convert_DAT_to_dataframe(filepath)  # <-- você precisa ter esta função na classe
                data_raw = None

            elif f.endswith(".xlsx") or f.endswith(".xls"):
                # ✅ Excel real (força engine) + fallback para texto disfarçado
                try:
                    data = pd.read_excel(filepath, engine="openpyxl")
                    data_raw = pd.read_excel(filepath, engine="openpyxl", header=None)
                except Exception:
                    # fallback: às vezes é texto com extensão .xlsx
                    data = read_text_auto(filepath, header="infer")
                    data_raw = read_text_auto(filepath, header=None)

            elif f.endswith(".csv") or f.endswith(".txt") or f.endswith(".tsv"):
                # ✅ Texto (CSV/TXT/TSV)
                data = read_text_auto(filepath, header="infer")
                data_raw = read_text_auto(filepath, header=None)

            else:
                # ✅ Outros: tenta como texto; se falhar, tenta como DAT
                try:
                    data = read_text_auto(filepath, header="infer")
                    data_raw = read_text_auto(filepath, header=None)
                except Exception:
                    data = self.convert_DAT_to_dataframe(filepath)
                    data_raw = None
            # =========================
            # 2) SE EXISTIR FORMATO #C/#R (em Excel/CSV), ARRUMA TABELA
            # =========================
            # (Para .DAT isso já vem arrumado por convert_DAT_to_dataframe)
            if data_raw is not None:
                data_fixed, ok = self.fix_table_if_has_C_R(data_raw)
                if ok:
                    data = data_fixed
            # =========================
            # 3) CASO (B): Y EM UMA LINHA '#C' (concentrações)
            # =========================
            if data_raw is not None and self.try_extract_y_from_row_anywhere(data_raw):
                self.X_raw = self.clean_numeric_data(self.X_raw)
                self.y_raw = self.clean_numeric_data(self.y_raw.reshape(-1, 1)).ravel()
                self.update_data_status()
                self.display_data_info()
                return
            if self.try_extract_y_from_row_anywhere(data):
                self.X_raw = self.clean_numeric_data(self.X_raw)
                self.y_raw = self.clean_numeric_data(self.y_raw.reshape(-1, 1)).ravel()
                self.update_data_status()
                self.display_data_info()
                return
            # =========================
            # 4) CASO (A): Y EM COLUNA (* ou $)
            # =========================
            y_cols = [c for c in data.columns if str(c).startswith("*") or str(c).startswith("$")]
            if len(y_cols) == 0:
                messagebox.showerror(
                    "Erro",
                    "Não encontrei Y.\n\n"
                    "Tentei:\n"
                    "1) Formato #C/#R (header interno)\n"
                    "2) Y em linha começando com #C (concentrações)\n"
                    "3) Y em coluna cujo nome começa com * ou $\n\n"
                    "Sugestão: verifique se o arquivo tem uma coluna Y marcada (* ou $), "
                    "ou me envie um print das primeiras linhas para ajustar o detector.",
                )
                return

            # Primeira coluna como nomes das amostras (se não numérica)
            first_is_sample_names = ('Unnamed: 0' in data.columns) or (not self.is_numeric_column(data.iloc[:, 0]))
            if first_is_sample_names:
                self.sample_names = data.iloc[:, 0].astype(str).values
                X_cols = [c for c in data.columns[1:] if c not in y_cols]
            else:
                self.sample_names = np.array([f"Sample_{i+1}" for i in range(len(data))], dtype=str)
                X_cols = [c for c in data.columns if c not in y_cols]
            self.X_raw = data[X_cols].values
            self.variable_names = list(map(str, X_cols))
            self.y_name = str(y_cols[0])
            self.y_raw = data[y_cols[0]].values
            # Limpar valores não numéricos
            self.X_raw = self.clean_numeric_data(self.X_raw)
            self.y_raw = self.clean_numeric_data(self.y_raw.reshape(-1, 1)).ravel()
            self.update_data_status()
            self.display_data_info()
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao carregar arquivo:\n{str(e)}")

   
    def load_X_file(self):
        """Carrega arquivo com variáveis X"""
        filepath = filedialog.askopenfilename(
            title="Selecionar arquivo X",
            filetypes=[
                ("Todos os formatos", "*.xlsx *.csv *.dat *.DAT"),
                ("Excel", "*.xlsx"),
                ("CSV", "*.csv"),
                ("DAT", "*.dat *.DAT")
            ]
        )
        if not filepath:
            return
        try:
            if filepath.endswith('.xlsx'):
                data = pd.read_excel(filepath)
            elif filepath.endswith('.csv'):
                data = pd.read_csv(filepath)
            elif filepath.endswith('.dat') or filepath.endswith('.DAT'):
                data = self.read_dat_file(filepath)
            else:
                messagebox.showerror("Erro", "Formato de arquivo não suportado")
                return
            # Primeira coluna como nomes das amostras
            if 'Unnamed: 0' in data.columns or not self.is_numeric_column(data.iloc[:, 0]):
                self.sample_names = data.iloc[:, 0].astype(str).values
                self.X_raw = data.iloc[:, 1:].values
                self.variable_names = list(data.columns[1:])
            else:
                self.sample_names = [f"Sample_{i+1}" for i in range(len(data))]
                self.X_raw = data.values
                self.variable_names = list(data.columns)
            self.X_raw = self.clean_numeric_data(self.X_raw)
            self.update_data_status()
            self.display_data_info()
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao carregar arquivo X:\n{str(e)}")
    def load_y_file(self):
        """Carrega arquivo com resposta Y"""
        filepath = filedialog.askopenfilename(
            title="Selecionar arquivo Y",
            filetypes=[
                ("Todos os formatos", "*.xlsx *.csv *.dat *.DAT"),
                ("Excel", "*.xlsx"),
                ("CSV", "*.csv"),
                ("DAT", "*.dat *.DAT")
            ]
        )
        if not filepath:
            return
        try:
            if filepath.endswith('.xlsx'):
                data = pd.read_excel(filepath)
            elif filepath.endswith('.csv'):
                data = pd.read_csv(filepath)
            elif filepath.endswith('.dat') or filepath.endswith('.DAT'):
                data = self.read_dat_file(filepath)
            else:
                messagebox.showerror("Erro", "Formato de arquivo não suportado")
                return
            # Usar última coluna numérica como Y
            numeric_cols = [col for col in data.columns if self.is_numeric_column(data[col])]
            if len(numeric_cols) > 0:
                self.y_name = numeric_cols[-1]
                self.y_raw = data[numeric_cols[-1]].values
            else:
                messagebox.showerror("Erro", "Nenhuma coluna numérica encontrada para Y")
                return
            self.y_raw = self.clean_numeric_data(self.y_raw.reshape(-1, 1)).ravel()
            self.update_data_status()
            self.display_data_info()   
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao carregar arquivo Y:\n{str(e)}")
    def read_dat_file(self, filepath):
        """Lê arquivo .DAT no formato específico"""
        with open(filepath, 'r') as f:
            lines = f.readlines()
        # Extrair informações do cabeçalho
        dimensions = None
        column_names = None
        row_names = None
        data_lines = []
        for line in lines:
            line = line.strip()
            if line.startswith('#D'):
                # Dimensões: #D nrows x ncols
                match = re.search(r'(\d+)x(\d+)', line)
                if match:
                    dimensions = (int(match.group(1)), int(match.group(2)))
            elif line.startswith('#C'):
                # Nomes das colunas
                column_names = line.replace('#C', '').strip().split('\t')
            elif line.startswith('#R'):
                # Nomes das linhas
                row_names = line.replace('#R', '').strip().split('\t')
            elif not line.startswith('#') and line:
                # Dados
                data_lines.append(line)
        # Processar dados
        data_values = []
        for line in data_lines:
            values = line.split('\t')
            # Remover valores vazios no final
            values = [v.strip() for v in values if v.strip()]
            data_values.append(values)
        # Criar DataFrame
        df = pd.DataFrame(data_values)
        # Adicionar nomes das linhas se disponíveis
        if row_names and len(row_names) == len(df):
            df.insert(0, 'Sample', row_names)
        # Adicionar nomes das colunas se disponíveis
        if column_names and len(column_names) == len(df.columns):
            df.columns = column_names
        return df
    def is_numeric_column(self, col):
        """Verifica se uma coluna é numérica"""
        try:
            pd.to_numeric(col, errors='coerce')
            return True
        except:
            return False
    def clean_numeric_data(self, data):
        """Remove valores não numéricos e converte para float"""
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)
        
        cleaned = np.zeros_like(data, dtype=float)
        for i in range(data.shape[1]):
            try:
                cleaned[:, i] = pd.to_numeric(data[:, i], errors='coerce')
            except:
                cleaned[:, i] = 0
        # Substituir NaN por 0
        cleaned = np.nan_to_num(cleaned, 0)
        return cleaned
    def update_data_status(self):
        """Atualiza o status dos dados carregados"""
        status_parts = []
        if self.X_raw is not None:
            status_parts.append(f"X: {self.X_raw.shape[0]} × {self.X_raw.shape[1]}")
        if self.y_raw is not None:
            status_parts.append(f"Y: {len(self.y_raw)} amostras")
        if status_parts:
            status_text = "\n".join(status_parts)
            self.data_status.configure(text=status_text, text_color="green")
        else:
            self.data_status.configure(text="Nenhum dado carregado", text_color="gray")
    def display_data_info(self):
        """Exibe informações dos dados carregados"""
        info_text = "=== DADOS CARREGADOS ===\n\n"
        if self.X_raw is not None:
            info_text += f"Matriz X:\n"
            info_text += f"  Dimensões: {self.X_raw.shape[0]} amostras × {self.X_raw.shape[1]} variáveis\n"
            info_text += f"  Variáveis: {', '.join(map(str, self.variable_names[:5]))}"
            if len(self.variable_names) > 5:
                info_text += f", ... ({len(self.variable_names)} no total)"
            info_text += "\n\n"
            # Mostrar primeiras linhas
            info_text += "Primeiras amostras:\n"
            df_preview = pd.DataFrame(self.X_raw[:5, :5], 
                                     index=self.sample_names[:5],
                                     columns=self.variable_names[:5])
            info_text += df_preview.to_string() + "\n\n"
        if self.y_raw is not None:
            info_text += f"\nResposta Y ({self.y_name}):\n"
            info_text += f"  N amostras: {len(self.y_raw)}\n"
            info_text += f"  Mín: {self.y_raw.min():.2f}\n"
            info_text += f"  Máx: {self.y_raw.max():.2f}\n"
            info_text += f"  Média: {self.y_raw.mean():.2f}\n"
            info_text += f"  Std: {self.y_raw.std():.2f}\n"
        self.data_text.delete("1.0", "end")
        self.data_text.insert("1.0", info_text)
    def preprocess_data(self):
        """Aplica pré-processamento nos dados"""
        if self.X_raw is None:
            raise ValueError("Dados X não carregados")
        # Preparar X — começa da matriz bruta
        X = self.X_raw.copy().astype(float)

        # ---- SNV (Standard Normal Variate) por linha ----
        if self.snv_var.get():
            X = self.apply_snv(X)

        # ---- Savitzky-Golay (janela=5, grau=2) ----
        if self.savgol_var.get():
            X = self.apply_savgol(X, window_length=5, polyorder=2)

        # ---- Normalização L2 por linha ----
        if self.norm_var.get():
            X = self.apply_normalization(X)

        # ---- Centrar / escalar ----
        if self.center_var.get() and self.scale_var.get():
            self.scaler_X = StandardScaler()
            self.X_data = self.scaler_X.fit_transform(X)
        elif self.center_var.get():
            self.scaler_X = StandardScaler(with_std=False)
            self.X_data = self.scaler_X.fit_transform(X)
        else:
            self.X_data = X
            self.scaler_X = None

        # Preparar Y (se disponível)
        if self.y_raw is not None:
            y = self.y_raw.copy().reshape(-1, 1)
            if self.center_var.get() and self.scale_var.get():
                self.scaler_y = StandardScaler()
                self.y_data = self.scaler_y.fit_transform(y).ravel()
            elif self.center_var.get():
                self.scaler_y = StandardScaler(with_std=False)
                self.y_data = self.scaler_y.fit_transform(y).ravel()
            else:
                self.y_data = y.ravel()
                self.scaler_y = None

    # ------------------------------------------------------------------
    # Métodos auxiliares de pré-processamento espectral
    # ------------------------------------------------------------------
    def apply_snv(self, X: np.ndarray) -> np.ndarray:
        """Standard Normal Variate: centraliza e escala cada espectro (linha)."""
        mean = X.mean(axis=1, keepdims=True)
        std  = X.std(axis=1, keepdims=True)
        std[std == 0] = 1.0          # evita divisão por zero
        return (X - mean) / std

    def apply_savgol(self, X: np.ndarray, window_length: int = 5,
                     polyorder: int = 2) -> np.ndarray:
        """Suavização Savitzky-Golay aplicada em cada espectro (linha)."""
        if X.shape[1] < window_length:
            return X                 # espectro muito curto — ignora
        return savgol_filter(X, window_length=window_length,
                             polyorder=polyorder, axis=1)

    def apply_normalization(self, X: np.ndarray) -> np.ndarray:
        """Normalização L2 por linha."""
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms
    def run_analysis(self):
        """Executa a análise selecionada"""
        if self.X_raw is None:
            messagebox.showerror("Erro", "Carregue os dados X primeiro!")
            return
        analysis = self.analysis_type.get()
        if analysis == "PLS" and self.y_raw is None:
            messagebox.showerror("Erro", "PLS requer dados Y! Carregue a resposta Y.")
            return
        try:
            # Pré-processar dados
            self.preprocess_data()
            # Número de componentes
            n_comp = int(self.n_components.get())
            max_comp = min(self.X_data.shape[0], self.X_data.shape[1]) - 1
            n_comp = min(n_comp, max_comp)
            # Executar análise
            if analysis == "PCA":
                self.run_pca(n_comp)
            else:  # PLS
                self.run_pls(n_comp)
            messagebox.showinfo("Sucesso", f"{analysis} executado com sucesso!")
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao executar análise:\n{str(e)}")
    def run_pca(self, n_components):
        """Executa PCA"""
        self.model_type = "PCA"
        self.model = PCA(n_components=n_components)
        scores = self.model.fit_transform(self.X_data)
        loadings = self.model.components_.T
        # Plotar resultados
        self.plot_scores(scores, "PCA")
        self.plot_loadings(loadings, "PCA")
        self.plot_variance_explained()
        self.plot_qt2("PCA")
        self.plot_mean_spectra()
        self.display_statistics_pca()
    def run_pls(self, n_components):
        """Executa PLS"""
        self.model_type = "PLS"
        self.model = PLSRegression(n_components=n_components, scale=False)
        self.model.fit(self.X_data, self.y_data)
        scores = self.model.x_scores_
        loadings = self.model.x_loadings_
        # Plotar resultados
        self.plot_scores(scores, "PLS", y_values=self.y_data)
        self.plot_loadings(loadings, "PLS")
        self.plot_variance_explained_pls()
        self.plot_qt2("PLS")
        self.plot_predicted_vs_real()
        self.plot_mean_spectra()
        self.display_statistics_pls()
    def plot_mean_spectra(self):
        """
        Plota o espectro médio por classe.

        Lógica de agrupamento (em ordem de prioridade):
          1. Se y_raw existe e tem ≤ 15 valores únicos → trata como variável categórica/discreta
             e usa cada valor único como classe.
          2. Se y_raw existe e é contínuo → divide em quartis (Q1/Q2/Q3/Q4).
          3. Se não há y_raw → plota apenas o espectro médio geral ± desvio padrão.

        O eixo X usa os nomes das variáveis (comprimentos de onda, etc.) quando disponíveis.
        """

        # Matriz a usar: pré-processada se disponível, senão bruta
        X = self.X_data if self.X_data is not None else self.X_raw
        if X is None:
            return

        # Eixo X (comprimentos de onda / índices de variável)
        n_vars = X.shape[1]
        try:
            x_axis = np.array(self.variable_names, dtype=float)
        except (ValueError, TypeError):
            x_axis = np.arange(n_vars)
        x_label = "Variável / Comprimento de onda"

        # ---------- definir grupos ----------
        paleta = plt.colormaps["tab10"]

        fig = Figure(figsize=(11, 7))
        ax  = fig.add_subplot(111)

        y = self.y_raw  # pode ser None

        if y is not None:
            unique_vals = np.unique(y)
            n_unique = len(unique_vals)

            if n_unique <= 15:
                # ---- Caso 1: classes discretas ----
                grupos = {str(v): np.where(y == v)[0] for v in unique_vals}
                titulo = "Espectro Medio por Classe (Y discreto)"
            else:
                # ---- Caso 2: Y contínuo → quartis ----
                q1, q2, q3 = np.percentile(y, [25, 50, 75])
                grupos = {
                    f"Q1 (<={q1:.2f})": np.where(y <= q1)[0],
                    f"Q2 ({q1:.2f}-{q2:.2f})": np.where((y > q1) & (y <= q2))[0],
                    f"Q3 ({q2:.2f}-{q3:.2f})": np.where((y > q2) & (y <= q3))[0],
                    f"Q4 (>{q3:.2f})": np.where(y > q3)[0],
                }
                titulo = "Espectro Medio por Quartil de Y"

            for k, (label, idx) in enumerate(grupos.items()):
                if len(idx) == 0:
                    continue
                espectros = X[idx, :]
                media = espectros.mean(axis=0)
                std   = espectros.std(axis=0)
                cor   = paleta(k % 10)
                ax.plot(x_axis, media, color=cor, linewidth=1.8,
                        label=f"{label} (n={len(idx)})")
                ax.fill_between(x_axis, media - std, media + std,
                                color=cor, alpha=0.15)
        else:
            # ---- Caso 3: sem Y — espectro médio geral ----
            media = X.mean(axis=0)
            std   = X.std(axis=0)
            ax.plot(x_axis, media, color="steelblue", linewidth=2,
                    label=f"Média geral (n={X.shape[0]})")
            ax.fill_between(x_axis, media - std, media + std,
                            color="steelblue", alpha=0.18,
                            label="+/-1 desvio padrao")
            titulo = "Espectro Medio Geral +/- Desvio Padrao"

        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel("Intensidade", fontsize=11)
        ax.set_title(titulo, fontsize=13, weight="bold")
        ax.legend(fontsize=9, loc="best")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()

        self._render_figure(self.espectro_médio_frame, fig)

    def plot_scores(self, scores, analysis_type, y_values=None):
        """Plota scores"""
        fig = Figure(figsize=(10, 8))
        if scores.shape[1] >= 2:
            # Gráfico de scores PC1 vs PC2
            ax = fig.add_subplot(111)
            if y_values is not None and analysis_type == "PLS":
                # Colorir por valor de Y
                scatter = ax.scatter(scores[:, 0], scores[:, 1], c=y_values, 
                                   cmap='viridis', s=100, alpha=0.6, edgecolors='black')
                fig.colorbar(scatter, ax=ax, label=self.y_name)
            else:
                ax.scatter(scores[:, 0], scores[:, 1], s=100, alpha=0.6, edgecolors='black')
            # Adicionar labels das amostras
            for i, name in enumerate(self.sample_names):
                ax.annotate(name, (scores[i, 0], scores[i, 1]), 
                          fontsize=8, alpha=0.7)
            ax.set_xlabel(f'PC1 ({self.get_variance_explained(0):.1f}%)', fontsize=12)
            ax.set_ylabel(f'PC2 ({self.get_variance_explained(1):.1f}%)', fontsize=12)
            ax.set_title(f'Scores - {analysis_type}', fontsize=14, weight='bold')
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
            ax.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
        fig.tight_layout()
        self._render_figure(self.scores_frame, fig)
    def plot_loadings(self, loadings, analysis_type):
        fig = Figure(figsize=(10, 8))
        if loadings.shape[1] >= 2:
            ax = fig.add_subplot(111)
            ax.scatter(loadings[:, 0], loadings[:, 1], s=100, alpha=0.6, edgecolors='black')
            # Adicionar labels das variáveis
            for i, name in enumerate(self.variable_names):
                ax.annotate(name, (loadings[i, 0], loadings[i, 1]), 
                          fontsize=8, alpha=0.7)
            ax.set_xlabel('PC1 Loading', fontsize=12)
            ax.set_ylabel('PC2 Loading', fontsize=12)
            ax.set_title(f'Loadings - {analysis_type}', fontsize=14, weight='bold')
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
            ax.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
        fig.tight_layout()
        self._render_figure(self.loadings_frame, fig)
    def plot_qt2(self, analysis_type):
        """
        Plota o gráfico Q (resíduos SPE) vs T² (Hotelling) para detecção de outliers.
        Exibe limites de confiança calculados pela distribuição F (T²) e chi-quadrado (Q).
        """

        n, p = self.X_data.shape  # amostras x variáveis

        # ---- obter scores e reconstrução ----
        if analysis_type == "PCA":
            scores = self.model.transform(self.X_data)          # (n, A)
            X_rec  = self.model.inverse_transform(scores)       # reconstrução
            A      = self.model.n_components
            # eigenvalues (variância por componente no espaço transformado)
            lambdas = self.model.explained_variance_             # shape (A,)
        else:  # PLS
            scores = self.model.x_scores_                       # (n, A)
            A      = self.model.n_components
            # Para PLS usa-se os loadings P para reconstruir X
            P      = self.model.x_loadings_                     # (p, A)
            X_rec  = scores @ P.T
            # variância dos scores por componente (proxy de eigenvalue)
            lambdas = np.var(scores, axis=0, ddof=1)

        # ---- Q residuals (SPE - Squared Prediction Error) ----
        E = self.X_data - X_rec
        Q = np.sum(E ** 2, axis=1)                              # (n,)

        # ---- T² de Hotelling ----
        # T²_i = sum_a (t_ia² / lambda_a)
        T2 = np.sum((scores ** 2) / lambdas[np.newaxis, :], axis=1)   # (n,)

        # ---- Limites de confiança (95 %) ----
        alpha = 0.05

        # Limite T²  → distribuição F de Fisher
        # T²_lim = A(n²-1) / [n(n-A)] * F(A, n-A, 1-alpha)
        f_crit = stats.f.ppf(1 - alpha, dfn=A, dfd=n - A)
        T2_lim = (A * (n ** 2 - 1)) / (n * (n - A)) * f_crit

        # Limite Q  → aproximação chi-quadrado (Jackson & Mudholkar, 1979)
        # Q_lim = theta1 * (c_alpha * sqrt(2*theta2*h0²)/theta1  + 1 + theta2*h0*(h0-1)/theta1²) ^ (1/h0)
        # onde theta_i = sum( eigenvalues_restantes ^ i )  e h0 = 1 - 2*theta1*theta3/(3*theta2²)
        # eigenvalues dos componentes *descartados* (resíduo)
        if analysis_type == "PCA":
            all_eig = self.model.explained_variance_
            # variância dos resíduos (componentes fora do modelo)
            pca_full = PCA(n_components=min(n, p) - 1)
            pca_full.fit(self.X_data)
            all_eig_full = pca_full.explained_variance_
            res_eig = all_eig_full[A:]
        else:
            # Para PLS usa variância das colunas residuais de X
            res_eig = np.var(E, axis=0, ddof=1)
            res_eig = res_eig[res_eig > 0]

        if len(res_eig) >= 3:
            theta1 = np.sum(res_eig)
            theta2 = np.sum(res_eig ** 2)
            theta3 = np.sum(res_eig ** 3)
            if theta2 > 0:
                h0 = 1 - (2 * theta1 * theta3) / (3 * theta2 ** 2)
                h0 = max(h0, 0.1)
                c_alpha = stats.norm.ppf(1 - alpha)
                Q_lim = theta1 * (
                    1
                    + c_alpha * np.sqrt(2 * theta2 * h0 ** 2) / theta1
                    + theta2 * h0 * (h0 - 1) / theta1 ** 2
                ) ** (1 / h0)
            else:
                Q_lim = np.percentile(Q, 95)
        else:
            Q_lim = np.percentile(Q, 95)

        # ---- Classificação das amostras ----
        # 0: dentro do modelo  1: outlier em T²  2: outlier em Q  3: outlier em ambos
        flags = np.zeros(n, dtype=int)
        flags[(T2 > T2_lim) & (Q <= Q_lim)] = 1
        flags[(T2 <= T2_lim) & (Q > Q_lim)] = 2
        flags[(T2 > T2_lim) & (Q > Q_lim)]  = 3

        cores    = {0: "steelblue",   1: "darkorange", 2: "green",       3: "crimson"}
        rotulos  = {0: "Normal",      1: "Outlier T2",  2: "Outlier Q",   3: "Outlier T2 e Q"}
        marcador = {0: "o",           1: "^",           2: "s",           3: "D"}

        # ---- Plotagem ----
        fig = Figure(figsize=(10, 7))
        ax  = fig.add_subplot(111)

        for grp in [0, 1, 2, 3]:
            idx = np.where(flags == grp)[0]
            if len(idx) == 0:
                continue
            ax.scatter(
                T2[idx], Q[idx],
                c=cores[grp], marker=marcador[grp],
                s=90, alpha=0.75, edgecolors="black", linewidths=0.6,
                label=f"{rotulos[grp]} ({len(idx)})",
                zorder=3
            )

        # Labels das amostras
        for i, name in enumerate(self.sample_names):
            ax.annotate(
                name, (T2[i], Q[i]),
                fontsize=7, alpha=0.65,
                xytext=(4, 4), textcoords="offset points"
            )

        # Linhas dos limites
        ax.axvline(T2_lim, color="darkorange", linestyle="--", linewidth=1.4,
                   label=f"Limite T2 95% ({T2_lim:.2f})")
        ax.axhline(Q_lim,  color="green",      linestyle="--", linewidth=1.4,
                   label=f"Limite Q 95%  ({Q_lim:.4f})")

        # Sombrear os quatro quadrantes
        ax_xlim = ax.get_xlim() if ax.get_xlim()[1] > T2_lim else (0, T2_lim * 1.5)
        ax_ylim = ax.get_ylim() if ax.get_ylim()[1] > Q_lim  else (0, Q_lim  * 1.5)

        ax.set_xlabel("T$^2$ de Hotelling", fontsize=12)
        ax.set_ylabel("Q Residual (SPE)", fontsize=12)
        ax.set_title(f"Grafico Q/T$^2$ - {analysis_type} ({A} componentes)\nDeteccao de Outliers (95% confianca)",
                     fontsize=13, weight="bold")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()

        self._render_figure(self.qt2_frame, fig)

    def plot_variance_explained(self):
        """Plota variância explicada (PCA)"""
        fig = Figure(figsize=(10, 6))
        var_exp = self.model.explained_variance_ratio_ * 100
        var_cum = np.cumsum(var_exp)
        ax1 = fig.add_subplot(111)
        x = np.arange(1, len(var_exp) + 1)
        ax1.bar(x, var_exp, alpha=0.6, label='Individual', color='steelblue')
        ax1.plot(x, var_cum, 'ro-', label='Cumulativa', linewidth=2, markersize=8)
        ax1.set_xlabel('Componente Principal', fontsize=12)
        ax1.set_ylabel('Variancia Explicada (%)', fontsize=12)
        ax1.set_title('Variancia Explicada por Componente', fontsize=14, weight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig.tight_layout()
        self._render_figure(self.variância_explicada_frame, fig)
    def plot_variance_explained_pls(self):
        """Plota variância explicada (PLS)"""
        fig = Figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        # Calcular R² acumulado
        n_comp = self.model.n_components
        r2_scores = []
        for i in range(1, n_comp + 1):
            model_temp = PLSRegression(n_components=i, scale=False)
            model_temp.fit(self.X_data, self.y_data)
            y_pred = model_temp.predict(self.X_data)
            r2 = 1 - np.sum((self.y_data - y_pred.ravel())**2) / np.sum((self.y_data - self.y_data.mean())**2)
            r2_scores.append(r2 * 100)
        x = np.arange(1, n_comp + 1)
        ax.plot(x, r2_scores, 'bo-', linewidth=2, markersize=8)
        ax.set_xlabel('Numero de Componentes', fontsize=12)
        ax.set_ylabel('R2 (%)', fontsize=12)
        ax.set_title('R2 vs Numero de Componentes (PLS)', fontsize=14, weight='bold')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._render_figure(self.variância_explicada_frame, fig)
    def get_variance_explained(self, component_idx):
        """Retorna variância explicada para um componente"""
        if self.model_type == "PCA":
            return self.model.explained_variance_ratio_[component_idx] * 100
        return 0
    def display_statistics_pca(self):
        for w in self.estatísticas_frame.winfo_children(): w.destroy()
        text_widget = ctk.CTkTextbox(self.estatísticas_frame)
        text_widget.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        stats_text = "=== ESTATÍSTICAS PCA ===\n\n"
        stats_text += f"Número de componentes: {self.model.n_components}\n\n"
        stats_text += "Variancia Explicada por Componente:\n"
        for i, var in enumerate(self.model.explained_variance_ratio_):
            stats_text += f"  PC{i+1}: {var*100:.2f}%\n"
        stats_text += f"\nVariancia Total Explicada: {np.sum(self.model.explained_variance_ratio_)*100:.2f}%\n"
        stats_text += "\n\nAutovalores:\n"
        for i, eigenval in enumerate(self.model.explained_variance_):
            stats_text += f"  PC{i+1}: {eigenval:.4f}\n"
        text_widget.insert("1.0", stats_text)
    def plot_predicted_vs_real(self):
        """
        Plota Predito vs Real para o modelo PLS.
        Inclui:
          - Pontos coloridos por residuo (divergente: azul=subestimado, vermelho=superestimado)
          - Linha de referencia ideal (y = x) tracejada
          - Linhas de +/- 1 RMSE (banda de tolerancia)
          - Anotacao dos 3 maiores residuos pelo nome da amostra
          - Metricas R2 e RMSE no canto do grafico
        """
        for w in self.predito_vs_real_frame.winfo_children():
            w.destroy()

        if self.model is None or self.model_type != "PLS":
            return
        if self.y_data is None:
            return

        y_real = self.y_data.ravel()
        y_pred = self.model.predict(self.X_data).ravel()
        residuos = y_pred - y_real

        # Metricas
        ss_res = np.sum(residuos ** 2)
        ss_tot = np.sum((y_real - y_real.mean()) ** 2)
        r2   = 1 - ss_res / ss_tot
        rmse = np.sqrt(np.mean(residuos ** 2))

        fig = Figure(figsize=(8, 7))
        ax  = fig.add_subplot(111)

        # Colorir pontos pelo residuo normalizado
        norm_res = residuos / (residuos.std() + 1e-9)
        vmax = max(abs(norm_res.max()), abs(norm_res.min()), 1.0)
        sc = ax.scatter(
            y_real, y_pred,
            c=norm_res, cmap="coolwarm", vmin=-vmax, vmax=vmax,
            s=80, edgecolors="white", linewidths=0.6, zorder=3, alpha=0.9
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Residuo normalizado", fontsize=9)

        # Linha ideal y = x
        mn = min(y_real.min(), y_pred.min())
        mx = max(y_real.max(), y_pred.max())
        margem = (mx - mn) * 0.05
        lims = [mn - margem, mx + margem]
        ax.plot(lims, lims, "--", color="0.35", linewidth=1.5,
                label="Ideal (y = x)", zorder=2)

        # Banda +/- RMSE
        ax.plot(lims, [l + rmse for l in lims], ":",
                color="steelblue", linewidth=1.2, alpha=0.7, label=f"+/- RMSE ({rmse:.3f})")
        ax.plot(lims, [l - rmse for l in lims], ":",
                color="steelblue", linewidth=1.2, alpha=0.7)
        ax.fill_between(lims,
                        [l - rmse for l in lims],
                        [l + rmse for l in lims],
                        color="steelblue", alpha=0.07)

        ax.set_xlim(lims)
        ax.set_ylim(lims)

        # Anotar os 3 maiores residuos (em valor absoluto)
        idx_top = np.argsort(np.abs(residuos))[::-1][:3]
        for i in idx_top:
            nome = self.sample_names[i] if self.sample_names is not None else str(i)
            ax.annotate(
                nome,
                xy=(y_real[i], y_pred[i]),
                xytext=(6, 6), textcoords="offset points",
                fontsize=8, color="0.25",
                arrowprops=dict(arrowstyle="-", color="0.6", lw=0.8)
            )

        # Metricas no canto superior esquerdo
        metricas_txt = "R$^2$ = {:.4f}\nRMSE = {:.4f}".format(r2, rmse)
        ax.text(
            0.04, 0.95,
            metricas_txt,
            transform=ax.transAxes,
            fontsize=11, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="0.75", alpha=0.9)
        )

        y_name = self.y_name if self.y_name else "Y"
        ax.set_xlabel(f"Real  ({y_name})", fontsize=12)
        ax.set_ylabel(f"Predito  ({y_name})", fontsize=12)
        ax.set_title("Predito vs Real  —  PLS", fontsize=14, weight="bold")
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()

        self._render_figure(self.predito_vs_real_frame, fig)

    def display_statistics_pls(self):
        """Exibe estatísticas do PLS"""
        for w in self.estatísticas_frame.winfo_children(): w.destroy()
        text_widget = ctk.CTkTextbox(self.estatísticas_frame)
        text_widget.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        # Calcular estatísticas
        y_pred = self.model.predict(self.X_data)
        residuals = self.y_data - y_pred.ravel()
        ss_total = np.sum((self.y_data - self.y_data.mean())**2)
        ss_res = np.sum(residuals**2)
        r2 = 1 - (ss_res / ss_total)
        rmse = np.sqrt(np.mean(residuals**2))
        mae = np.mean(np.abs(residuals))
        stats_text = "=== ESTATÍSTICAS PLS ===\n\n"
        stats_text += f"Número de componentes: {self.model.n_components}\n\n"
        stats_text += "Métricas de Ajuste:\n"
        stats_text += f"  R2: {r2*100:.2f}%\n"
        stats_text += f"  RMSE: {rmse:.4f}\n"
        stats_text += f"  MAE: {mae:.4f}\n"
        stats_text += "\n\nEstatísticas dos Resíduos:\n"
        stats_text += f"  Media: {residuals.mean():.4f}\n"
        stats_text += f"  Std: {residuals.std():.4f}\n"
        stats_text += f"  Mín: {residuals.min():.4f}\n"
        stats_text += f"  Máx: {residuals.max():.4f}\n" 
        text_widget.insert("1.0", stats_text)
    def export_results(self, result_type):
        """Exporta resultados"""
        if self.model is None:
            messagebox.showerror("Erro", "Execute uma análise primeiro!")
            return
        try:
            if result_type == "scores":
                if self.model_type == "PCA":
                    scores = self.model.transform(self.X_data)
                else:  # PLS
                    scores = self.model.x_scores_
                
                df = pd.DataFrame(
                    scores,
                    index=self.sample_names,
                    columns=[f'PC{i+1}' for i in range(scores.shape[1])])
                
                filepath = filedialog.asksaveasfilename(
                    defaultextension=".xlsx",
                    filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")])
                
                if filepath:
                    if filepath.endswith('.xlsx'):
                        df.to_excel(filepath)
                    else:
                        df.to_csv(filepath)
                    messagebox.showinfo("Sucesso", "Scores salvos com sucesso!")
            elif result_type == "loadings":
                if self.model_type == "PCA":
                    loadings = self.model.components_.T
                else:  # PLS
                    loadings = self.model.x_loadings_
                df = pd.DataFrame(
                    loadings,
                    index=self.variable_names,
                    columns=[f'PC{i+1}' for i in range(loadings.shape[1])])
                filepath = filedialog.asksaveasfilename(
                    defaultextension=".xlsx",
                    filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")])
                if filepath:
                    if filepath.endswith('.xlsx'):
                        df.to_excel(filepath)
                    else:
                        df.to_csv(filepath)
                    messagebox.showinfo("Sucesso", "Loadings salvos com sucesso!")
            elif result_type == "plots":
                filepath = filedialog.asksaveasfilename(
                    defaultextension=".png",
                    filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
                if filepath:
                    # Criar figura com todos os gráficos
                    fig = Figure(figsize=(16, 12))
                    # Subplot 1: Scores
                    if self.model_type == "PCA":
                        scores = self.model.transform(self.X_data)
                    else:
                        scores = self.model.x_scores_
                    ax1 = fig.add_subplot(2, 2, 1)
                    ax1.scatter(scores[:, 0], scores[:, 1], s=100, alpha=0.6, edgecolors='black')
                    for i, name in enumerate(self.sample_names):
                        ax1.annotate(name, (scores[i, 0], scores[i, 1]), fontsize=8, alpha=0.7)
                    ax1.set_xlabel(f'PC1')
                    ax1.set_ylabel(f'PC2')
                    ax1.set_title(f'Scores - {self.model_type}')
                    ax1.grid(True, alpha=0.3)
                    # Subplot 2: Loadings
                    if self.model_type == "PCA":
                        loadings = self.model.components_.T
                    else:
                        loadings = self.model.x_loadings_
                    ax2 = fig.add_subplot(2, 2, 2)
                    ax2.scatter(loadings[:, 0], loadings[:, 1], s=100, alpha=0.6, edgecolors='black')
                    for i, name in enumerate(self.variable_names):
                        ax2.annotate(name, (loadings[i, 0], loadings[i, 1]), fontsize=8, alpha=0.7)
                    ax2.set_xlabel('PC1 Loading')
                    ax2.set_ylabel('PC2 Loading')
                    ax2.set_title(f'Loadings - {self.model_type}')
                    ax2.grid(True, alpha=0.3)
                    fig.tight_layout()
                    fig.savefig(filepath, dpi=300, bbox_inches='tight')
                    messagebox.showinfo("Sucesso", "Gráficos salvos com sucesso!")
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao exportar:\n{str(e)}")
if __name__ == "__main__":
    app = ChemometricsApp()
    app.mainloop()