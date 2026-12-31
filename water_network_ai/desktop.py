"""Legacy desktop adapter retained for compatibility during V2 migration."""
from __future__ import annotations
import json, logging, threading, time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from .contracts import AppConfig, WaterNetworkData, RegressionResult, PSOHourResult, OptimizationResult
from .data import CSVService, SchemaDetector
from .models import XGBoostRegressionService
from .optimization import SurrogatePSOOptimizer
from .hydraulics import WNTRService
from .plots import PlotFactory
logger = logging.getLogger(__name__)

class WaterNetworkApp:
    """Tkinter desktop application."""

    def __init__(self, root: tk.Tk, log_file: str | None = None):
        self.root = root
        self.log_file = Path(log_file).resolve() if log_file else None
        self.config = AppConfig()
        self.data: Optional[WaterNetworkData] = None

        # Separate model roles prevent accidental feature-space mismatch.
        self.critical_model = XGBoostRegressionService(self.config)
        self.downstream_model = XGBoostRegressionService(self.config)
        self.pso = SurrogatePSOOptimizer(self.config)
        self.optimization_result: Optional[OptimizationResult] = None

        self._current_plot: Optional[plt.Figure] = None
        self._working = False
        self._table_column_order: List[str] = []

        self._configure_root()
        self._configure_style()
        self._build_menu()
        self._build_layout()
        self._set_status("Ready. Load a CSV dataset to begin.")

    # --------------------------- UI construction ---------------------------

    def _configure_root(self) -> None:
        self.root.title("Water Network AI Analyzer - V2 Foundation (research preview)")
        self.root.geometry("1380x860")
        self.root.minsize(1080, 700)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_style(self) -> None:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 17, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10))
        style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))
        style.configure("Treeview", rowheight=25)

    def _build_menu(self) -> None:
        menubar = tk.Menu(self.root)

        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Load CSV", command=self.load_csv)
        file_menu.add_command(label="Save Dataset", command=self.save_dataset)
        file_menu.add_separator()
        file_menu.add_command(label="Save Critical Model", command=self.save_critical_model)
        file_menu.add_command(label="Load Critical Model", command=self.load_critical_model)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)

        model_menu = tk.Menu(menubar, tearoff=False)
        model_menu.add_command(label="Train Critical-Point Model", command=self.train_critical_model)
        model_menu.add_command(label="Predict Critical Points", command=self.predict_critical_points_dialog)
        model_menu.add_command(label="Show Model Evaluation", command=self.show_model_evaluation)
        menubar.add_cascade(label="Machine Learning", menu=model_menu)

        optimization_menu = tk.Menu(menubar, tearoff=False)
        optimization_menu.add_command(label="Run PRV Optimization", command=self.run_pso)
        optimization_menu.add_command(label="Export Optimization CSV", command=self.export_optimization)
        menubar.add_cascade(label="Optimization", menu=optimization_menu)

        simulation_menu = tk.Menu(menubar, tearoff=False)
        simulation_menu.add_command(label="Run WNTR / EPANET INP", command=self.run_wntr_dialog)
        menubar.add_cascade(label="Hydraulics", menu=simulation_menu)

        help_menu = tk.Menu(menubar, tearoff=False)
        help_menu.add_command(label="About", command=self.show_about)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=menubar)

    def _build_layout(self) -> None:
        header = ttk.Frame(self.root, padding=(16, 12))
        header.pack(fill=tk.X)
        ttk.Label(header, text="Water Network AI Analyzer", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(
            header,
            text="Leakage-safe ML · Surrogate PSO · Optional WNTR",
            style="Subtitle.TLabel",
        ).pack(side=tk.LEFT, padx=(18, 0), pady=(6, 0))

        toolbar = ttk.Frame(self.root, padding=(16, 0, 16, 10))
        toolbar.pack(fill=tk.X)
        for label, command in [
            ("Load CSV", self.load_csv),
            ("Save CSV", self.save_dataset),
            ("Train Critical Model", self.train_critical_model),
            ("Predict", self.predict_critical_points_dialog),
            ("Run PSO", self.run_pso),
            ("Analyze Downstream", self.analyze_downstream),
            ("WNTR INP", self.run_wntr_dialog),
        ]:
            ttk.Button(toolbar, text=label, command=command).pack(side=tk.LEFT, padx=(0, 8))

        self.progress = ttk.Progressbar(toolbar, mode="indeterminate", length=180)
        self.progress.pack(side=tk.RIGHT)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 10))

        self.overview_tab = ttk.Frame(self.notebook)
        self.data_tab = ttk.Frame(self.notebook)
        self.model_tab = ttk.Frame(self.notebook)
        self.optimization_tab = ttk.Frame(self.notebook)
        self.log_tab = ttk.Frame(self.notebook)

        self.notebook.add(self.overview_tab, text="Overview")
        self.notebook.add(self.data_tab, text="Data")
        self.notebook.add(self.model_tab, text="Model")
        self.notebook.add(self.optimization_tab, text="Optimization")
        self.notebook.add(self.log_tab, text="Log")

        self._build_overview_tab()
        self._build_data_tab()
        self._build_model_tab()
        self._build_optimization_tab()
        self._build_log_tab()

        status_frame = ttk.Frame(self.root, padding=(16, 0, 16, 10))
        status_frame.pack(fill=tk.X)
        self.status_var = tk.StringVar()
        ttk.Label(status_frame, textvariable=self.status_var).pack(side=tk.LEFT)

    def _build_overview_tab(self) -> None:
        container = ttk.Frame(self.overview_tab, padding=16)
        container.pack(fill=tk.BOTH, expand=True)
        ttk.Label(container, text="Dataset & Schema", style="Section.TLabel").pack(anchor="w")
        self.overview_text = tk.Text(container, wrap=tk.WORD, height=20, font=("Consolas", 10))
        self.overview_text.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.overview_text.configure(state=tk.DISABLED)

    def _build_data_tab(self) -> None:
        controls = ttk.Frame(self.data_tab, padding=(10, 10, 10, 4))
        controls.pack(fill=tk.X)
        ttk.Label(controls, text="Filter rows:").pack(side=tk.LEFT)
        self.filter_var = tk.StringVar()
        entry = ttk.Entry(controls, textvariable=self.filter_var, width=35)
        entry.pack(side=tk.LEFT, padx=(8, 8))
        entry.bind("<KeyRelease>", lambda _event: self._populate_data_table())
        ttk.Label(controls, text="Double-click a cell to edit.").pack(side=tk.LEFT, padx=(12, 0))

        frame = ttk.Frame(self.data_tab, padding=(10, 4, 10, 10))
        frame.pack(fill=tk.BOTH, expand=True)
        self.data_tree = ttk.Treeview(frame, show="headings")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=self.data_tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=self.data_tree.xview)
        self.data_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.data_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.data_tree.bind("<Double-1>", self._edit_cell)

    def _build_model_tab(self) -> None:
        top = ttk.Frame(self.model_tab, padding=12)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Train / Retrain", command=self.train_critical_model).pack(side=tk.LEFT)
        ttk.Button(top, text="Evaluation Plot", command=self.show_model_evaluation).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="Feature Importance", command=self.show_feature_importance).pack(side=tk.LEFT)

        body = ttk.Panedwindow(self.model_tab, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=2)

        ttk.Label(left, text="Metrics", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        self.metrics_tree = ttk.Treeview(left, columns=("Metric", "Value"), show="headings", height=12)
        self.metrics_tree.heading("Metric", text="Metric")
        self.metrics_tree.heading("Value", text="Value")
        self.metrics_tree.column("Metric", width=160)
        self.metrics_tree.column("Value", width=140)
        self.metrics_tree.pack(fill=tk.BOTH, expand=True)

        ttk.Label(right, text="Per-target Evaluation / Model Details", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        self.model_text = tk.Text(right, wrap=tk.WORD, font=("Consolas", 10))
        self.model_text.pack(fill=tk.BOTH, expand=True)
        self.model_text.configure(state=tk.DISABLED)

    def _build_optimization_tab(self) -> None:
        top = ttk.Frame(self.optimization_tab, padding=12)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Run PSO", command=self.run_pso).pack(side=tk.LEFT)
        ttk.Button(top, text="Optimization Plot", command=self.show_optimization_plot).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="Convergence", command=self.show_convergence_dialog).pack(side=tk.LEFT)
        ttk.Button(top, text="Export CSV", command=self.export_optimization).pack(side=tk.LEFT, padx=8)

        frame = ttk.Frame(self.optimization_tab, padding=(12, 0, 12, 12))
        frame.pack(fill=tk.BOTH, expand=True)
        cols = ("Hour", "Demand", "Objective", "DownMin", "DownMean", "DownMax", "CriticalMin")
        self.optim_tree = ttk.Treeview(frame, columns=cols, show="headings")
        for col in cols:
            self.optim_tree.heading(col, text=col)
            self.optim_tree.column(col, width=120, anchor="center")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=self.optim_tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=self.optim_tree.xview)
        self.optim_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.optim_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

    def _build_log_tab(self) -> None:
        frame = ttk.Frame(self.log_tab, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(frame, wrap=tk.WORD, font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.insert(tk.END, f"Log file: {self.log_file}\n" if self.log_file else "Log output: console and application log panel.\n")
        self.log_text.configure(state=tk.DISABLED)

    # --------------------------- generic helpers ---------------------------

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)
        self._append_log(text)

    def _append_log(self, text: str) -> None:
        if not hasattr(self, "log_text"):
            return
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{timestamp}] {text}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _set_working(self, working: bool, status: Optional[str] = None) -> None:
        self._working = working
        if working:
            self.progress.start(12)
        else:
            self.progress.stop()
        if status:
            self._set_status(status)

    def _run_task(
        self,
        label: str,
        function: Callable[[], Any],
        on_success: Callable[[Any], None],
    ) -> None:
        if self._working:
            messagebox.showinfo("Busy", "Another operation is still running.")
            return
        self._set_working(True, label)

        def worker() -> None:
            try:
                value = function()
            except Exception as exc:  # keep Tk calls on main thread
                logger.exception("Background task failed: %s", label)
                self.root.after(0, lambda exc=exc, label=label: self._task_error(label, exc))
                return
            self.root.after(0, lambda value=value, cb=on_success: self._task_success(cb, value))

        threading.Thread(target=worker, daemon=True).start()

    def _task_error(self, label: str, exc: Exception) -> None:
        self._set_working(False, f"Failed: {label}")
        messagebox.showerror("Error", f"{label}\n\n{type(exc).__name__}: {exc}")

    def _task_success(self, callback: Callable[[Any], None], value: Any) -> None:
        try:
            callback(value)
        finally:
            self._set_working(False)

    def _require_data(self) -> WaterNetworkData:
        if self.data is None:
            raise RuntimeError("Load a CSV dataset first.")
        return self.data

    @staticmethod
    def _numeric(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
        out = df.loc[:, list(columns)].copy()
        for c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out.replace([np.inf, -np.inf], np.nan)

    # --------------------------- data actions ---------------------------

    def load_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Water Network CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            raw = CSVService.load(path)
            schema = SchemaDetector.detect(raw)
            self.data = WaterNetworkData(raw=raw, schema=schema, source_path=Path(path))
            self.critical_model = XGBoostRegressionService(self.config)
            self.downstream_model = XGBoostRegressionService(self.config)
            self.optimization_result = None
            self._refresh_all()
            self._set_status(f"Loaded {Path(path).name}: {len(raw)} rows x {len(raw.columns)} columns")
        except Exception as exc:
            logger.exception("Load CSV failed")
            messagebox.showerror("Load Error", str(exc))

    def save_dataset(self) -> None:
        if self.data is None:
            messagebox.showerror("Error", "Load a dataset first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save Dataset",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return
        try:
            CSVService.save(self.data.raw, path)
            self._set_status(f"Saved dataset: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))

    def _refresh_all(self) -> None:
        self._refresh_overview()
        self._populate_data_table()
        self._refresh_model_view()
        self._refresh_optimization_view()

    def _refresh_overview(self) -> None:
        self.overview_text.configure(state=tk.NORMAL)
        self.overview_text.delete("1.0", tk.END)
        if self.data is None:
            self.overview_text.insert(tk.END, "No dataset loaded.")
        else:
            raw = self.data.raw
            schema = self.data.schema
            numeric = raw.apply(pd.to_numeric, errors="coerce")
            missing = int(numeric.isna().sum().sum())
            content = [
                f"Source: {self.data.source_path or 'In-memory'}",
                f"Shape: {len(raw)} rows x {len(raw.columns)} columns",
                f"Numeric/missing cells after coercion: {missing}",
                "",
                "Detected schema",
                "---------------",
                f"PRV columns ({len(schema.prv_columns)}): {schema.prv_columns}",
                f"Point After Valve ({len(schema.point_after_valve_columns)}): {schema.point_after_valve_columns}",
                f"Critical Point ({len(schema.critical_point_columns)}): {schema.critical_point_columns}",
                f"Demand/Deby: {schema.demand_column}",
                f"Other columns ({len(schema.ignored_columns)}): {schema.ignored_columns}",
                "",
                "Model roles",
                "-----------",
                "Critical model: [Point After Valve + Demand] -> [Critical Points]",
                "PSO surrogate: [PRV settings + Demand] -> [Point After Valve pressures]",
                "PSO uses the learned surrogate; it is not a hydraulic solver.",
                "WNTR/EPANET is used only when a real INP file is supplied.",
            ]
            self.overview_text.insert(tk.END, "\n".join(content))
        self.overview_text.configure(state=tk.DISABLED)

    def _populate_data_table(self) -> None:
        for item in self.data_tree.get_children():
            self.data_tree.delete(item)
        if self.data is None:
            return

        df = self.data.raw
        query = self.filter_var.get().strip().lower() if hasattr(self, "filter_var") else ""
        display = df
        if query:
            mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(query, na=False)).any(axis=1)
            display = df.loc[mask]

        self._table_column_order = list(df.columns)
        self.data_tree.configure(columns=self._table_column_order)
        for col in self._table_column_order:
            self.data_tree.heading(col, text=col)
            self.data_tree.column(col, width=120, minwidth=80, anchor="center", stretch=False)

        for idx, row in display.head(5000).iterrows():
            values = ["" if pd.isna(row[c]) else row[c] for c in self._table_column_order]
            self.data_tree.insert("", "end", iid=str(idx), values=values)

    def _edit_cell(self, event: tk.Event) -> None:
        if self.data is None:
            return
        region = self.data_tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        item_id = self.data_tree.identify_row(event.y)
        column_id = self.data_tree.identify_column(event.x)
        if not item_id or not column_id:
            return
        col_index = int(column_id[1:]) - 1
        if col_index >= len(self._table_column_order):
            return
        column_name = self._table_column_order[col_index]
        try:
            df_index: Any = int(item_id) if item_id.isdigit() and int(item_id) in self.data.raw.index else item_id
            current = self.data.raw.at[df_index, column_name]
        except Exception:
            return

        value = simpledialog.askstring("Edit Cell", f"{column_name}", initialvalue=str(current))
        if value is None:
            return
        self.data.raw.at[df_index, column_name] = value
        # Data changes invalidate trained models and optimization results.
        self.critical_model = XGBoostRegressionService(self.config)
        self.downstream_model = XGBoostRegressionService(self.config)
        self.optimization_result = None
        self._refresh_all()
        self._set_status(f"Edited row {df_index}, column {column_name}. Models invalidated.")

    # --------------------------- ML actions ---------------------------

    def train_critical_model(self) -> None:
        try:
            data = self._require_data()
            SchemaDetector.validate_for_critical_model(data.schema)
            features = data.schema.point_after_valve_columns + [data.schema.demand_column]  # type: ignore[list-item]
            targets = data.schema.critical_point_columns
        except Exception as exc:
            messagebox.showerror("Cannot Train", str(exc))
            return

        def task() -> RegressionResult:
            return self.critical_model.train(data.raw, features, targets, tune=True)

        def done(result: RegressionResult) -> None:
            self._refresh_model_view()
            self.notebook.select(self.model_tab)
            self._set_status(
                f"Critical model trained | R²={result.metrics['R2']:.3f} | RMSE={result.metrics['RMSE']:.3f}"
            )
            messagebox.showinfo(
                "Training Complete",
                f"Hold-out R²: {result.metrics['R2']:.4f}\n"
                f"Hold-out RMSE: {result.metrics['RMSE']:.4f}\n"
                f"MAE: {result.metrics['MAE']:.4f}\n"
                f"Training time: {result.training_seconds:.2f} s",
            )

        self._run_task("Training leakage-safe critical-point XGBoost model...", task, done)

    def _refresh_model_view(self) -> None:
        for item in self.metrics_tree.get_children():
            self.metrics_tree.delete(item)
        self.model_text.configure(state=tk.NORMAL)
        self.model_text.delete("1.0", tk.END)

        result = self.critical_model.result
        if result is None:
            self.model_text.insert(tk.END, "No critical-point model trained yet.")
            self.model_text.configure(state=tk.DISABLED)
            return

        for name, value in result.metrics.items():
            shown = "nan" if not np.isfinite(value) else f"{value:.6f}"
            self.metrics_tree.insert("", "end", values=(name, shown))
        self.metrics_tree.insert("", "end", values=("Training seconds", f"{result.training_seconds:.2f}"))
        if result.best_cv_score is not None:
            self.metrics_tree.insert("", "end", values=("Best CV neg-RMSE", f"{result.best_cv_score:.6f}"))

        lines = [
            f"Features: {result.feature_names}",
            f"Targets: {result.target_names}",
            "",
            "Per-target metrics:",
            result.per_target_metrics.to_string(index=False),
            "",
            "Best hyperparameters:",
            json.dumps(result.best_params, indent=2, default=str) if result.best_params else "Tuning skipped (small dataset).",
            "",
            "Leakage controls:",
            "- Train/test split occurs before pipeline fitting.",
            "- KNNImputer is fitted inside the sklearn Pipeline.",
            "- IQRClipper is fitted inside each CV fold.",
            "- Targets are never imputed.",
            "- No StandardScaler is used because XGBoost does not require feature scaling.",
        ]
        self.model_text.insert(tk.END, "\n".join(lines))
        self.model_text.configure(state=tk.DISABLED)

    def predict_critical_points_dialog(self) -> None:
        result = self.critical_model.result
        if result is None:
            messagebox.showerror("Error", "Train or load the critical-point model first.")
            return
        if self.data is None:
            messagebox.showerror("Error", "Load a dataset first.")
            return

        window = tk.Toplevel(self.root)
        window.title("Predict Critical Points")
        window.geometry("560x650")

        outer = ttk.Frame(window, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)
        ttk.Label(outer, text="Enter feature values", style="Section.TLabel").pack(anchor="w")

        canvas = tk.Canvas(outer, highlightthickness=0)
        scroll = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        form = ttk.Frame(canvas)
        form.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=form, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=8)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        entries: Dict[str, tk.StringVar] = {}
        for feature in result.feature_names:
            row = ttk.Frame(form)
            row.pack(fill=tk.X, pady=3)
            ttk.Label(row, text=feature, width=28).pack(side=tk.LEFT)
            numeric = pd.to_numeric(self.data.raw[feature], errors="coerce") if feature in self.data.raw else pd.Series(dtype=float)
            default = float(numeric.median()) if numeric.notna().any() else 0.0
            var = tk.StringVar(value=f"{default:.6g}")
            ttk.Entry(row, textvariable=var, width=22).pack(side=tk.LEFT)
            entries[feature] = var

        def do_predict() -> None:
            try:
                frame = pd.DataFrame([{name: float(var.get()) for name, var in entries.items()}])
                pred = self.critical_model.predict_frame(frame).iloc[0]
                text = "\n".join(f"{name}: {value:.4f}" for name, value in pred.items())
                messagebox.showinfo("Critical-Point Prediction", text, parent=window)
            except Exception as exc:
                messagebox.showerror("Prediction Error", str(exc), parent=window)

        ttk.Button(window, text="Predict", command=do_predict).pack(pady=(0, 12))

    def show_model_evaluation(self) -> None:
        result = self.critical_model.result
        if result is None or result.y_test.size == 0:
            messagebox.showerror("Error", "Train the critical-point model first.")
            return
        self._show_figure(PlotFactory.actual_vs_predicted(result), "Model Evaluation")

    def show_feature_importance(self) -> None:
        result = self.critical_model.result
        if result is None:
            messagebox.showerror("Error", "Train the critical-point model first.")
            return
        self._show_figure(PlotFactory.feature_importance(result), "Feature Importance")

    def save_critical_model(self) -> None:
        if self.critical_model.result is None:
            messagebox.showerror("Error", "No trained critical model to save.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".joblib",
            filetypes=[("Joblib model", "*.joblib")],
        )
        if not path:
            return
        try:
            self.critical_model.save(path)
            self._set_status(f"Saved critical model: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Save Model Error", str(exc))

    def load_critical_model(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Joblib model", "*.joblib"), ("All files", "*.*")])
        if not path:
            return
        try:
            if not messagebox.askyesno("Trusted local model", "Only load a model file you created or trust. Joblib files may execute code. Continue?"):
                return
            self.critical_model.load(path, trusted=True)
            self._refresh_model_view()
            self._set_status(f"Loaded critical model: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Load Model Error", str(exc))

    # --------------------------- PSO actions ---------------------------

    def _derive_prv_bounds(self, data: WaterNetworkData) -> List[Tuple[float, float]]:
        frame = self._numeric(data.raw, data.schema.prv_columns)
        bounds: List[Tuple[float, float]] = []
        for col in data.schema.prv_columns:
            values = frame[col].dropna().to_numpy(dtype=float)
            if values.size < 2:
                bounds.append((self.config.min_prv, self.config.max_prv))
                continue
            low = float(np.quantile(values, 0.01))
            high = float(np.quantile(values, 0.99))
            spread = max(high - low, 1.0)
            low = max(self.config.min_prv, low - 0.08 * spread)
            high = min(self.config.max_prv, high + 0.08 * spread)
            if high - low < 0.5:
                midpoint = (high + low) / 2.0
                low = max(self.config.min_prv, midpoint - 0.5)
                high = min(self.config.max_prv, midpoint + 0.5)
            bounds.append((low, high))
        return bounds

    def run_pso(self) -> None:
        try:
            data = self._require_data()
            SchemaDetector.validate_for_pso(data.schema)
        except Exception as exc:
            messagebox.showerror("Cannot Optimize", str(exc))
            return

        # Ask how many rows/hours to optimize without demanding exactly 24.
        max_hours = min(self.config.optimization_hours, len(data.raw))
        hours = simpledialog.askinteger(
            "Optimization Hours",
            f"Number of sequential rows/hours to optimize (1-{max_hours}):",
            initialvalue=max_hours,
            minvalue=1,
            maxvalue=max_hours,
            parent=self.root,
        )
        if not hours:
            return

        def task() -> OptimizationResult:
            schema = data.schema
            demand_col = schema.demand_column
            assert demand_col is not None

            # Surrogate A: historical PRV + demand -> downstream/point-after-valve pressure.
            down_features = schema.prv_columns + [demand_col]
            self.downstream_model.train(
                data.raw,
                down_features,
                schema.point_after_valve_columns,
                tune=True,
            )

            # Surrogate B: downstream + demand -> critical pressure.
            critical_features = schema.point_after_valve_columns + [demand_col]
            self.critical_model.train(
                data.raw,
                critical_features,
                schema.critical_point_columns,
                tune=True,
            )

            bounds = self._derive_prv_bounds(data)
            demand_series = pd.to_numeric(data.raw[demand_col], errors="coerce")
            if demand_series.notna().sum() == 0:
                raise ValueError(f"Demand column '{demand_col}' has no numeric values.")
            demand_series = demand_series.interpolate(limit_direction="both").fillna(demand_series.median())

            prv_history = self._numeric(data.raw, schema.prv_columns)
            # For reference settings only; never used to fit test evaluation.
            prv_history = prv_history.interpolate(limit_direction="both")
            for col in prv_history.columns:
                if prv_history[col].isna().all():
                    prv_history[col] = (self.config.min_prv + self.config.max_prv) / 2.0
                else:
                    prv_history[col] = prv_history[col].fillna(prv_history[col].median())

            def downstream_predict(settings_matrix: np.ndarray, demand: float) -> np.ndarray:
                settings_matrix = np.atleast_2d(np.asarray(settings_matrix, dtype=float))
                frame = pd.DataFrame(settings_matrix, columns=schema.prv_columns)
                frame[demand_col] = float(demand)
                return self.downstream_model.predict_frame(frame).to_numpy(dtype=float)

            def critical_predict(downstream_matrix: np.ndarray, demand: float) -> np.ndarray:
                downstream_matrix = np.atleast_2d(np.asarray(downstream_matrix, dtype=float))
                frame = pd.DataFrame(downstream_matrix, columns=schema.point_after_valve_columns)
                frame[demand_col] = float(demand)
                return self.critical_model.predict_frame(frame).to_numpy(dtype=float)

            hour_results: List[PSOHourResult] = []
            previous: Optional[np.ndarray] = None
            start = time.perf_counter()

            for h in range(hours):
                demand = float(demand_series.iloc[h])
                reference = prv_history.iloc[h].to_numpy(dtype=float)
                settings, downstream, score, convergence = self.pso.optimize_hour(
                    demand=demand,
                    prv_bounds=bounds,
                    downstream_predictor=downstream_predict,
                    critical_predictor=critical_predict,
                    previous_settings=previous,
                    reference_settings=reference,
                )

                critical_input = {
                    name: float(value)
                    for name, value in zip(schema.point_after_valve_columns, downstream)
                }
                critical_input[demand_col] = demand
                critical_pred = self.critical_model.predict_frame(pd.DataFrame([critical_input]))
                critical = critical_pred.iloc[0].to_numpy(dtype=float)

                hour_results.append(
                    PSOHourResult(
                        hour=h + 1,
                        demand=demand,
                        prv_settings=settings,
                        downstream_pressures=downstream,
                        critical_pressures=critical,
                        objective=float(score),
                        convergence=list(convergence),
                    )
                )
                previous = settings.copy()

            return OptimizationResult(
                hours=hour_results,
                prv_names=schema.prv_columns,
                downstream_names=schema.point_after_valve_columns,
                critical_names=schema.critical_point_columns,
                total_seconds=time.perf_counter() - start,
            )

        def done(result: OptimizationResult) -> None:
            self.optimization_result = result
            self._refresh_model_view()
            self._refresh_optimization_view()
            self.notebook.select(self.optimization_tab)
            violations = sum(
                int(np.sum((x.downstream_pressures < self.config.min_pressure) | (x.downstream_pressures > self.config.max_pressure)))
                for x in result.hours
            )
            self._set_status(
                f"PSO complete | {len(result.hours)} hours | downstream constraint violations={violations} | {result.total_seconds:.2f}s"
            )
            messagebox.showinfo(
                "Optimization Complete",
                f"Optimized hours: {len(result.hours)}\n"
                f"PRVs: {len(result.prv_names)}\n"
                f"Downstream constraint violations: {violations}\n"
                f"Optimization time: {result.total_seconds:.2f} s\n\n"
                "Method: data-driven surrogate analysis. UNVERIFIED by a hydraulic solver.",
            )

        self._run_task("Training surrogate models and running PSO...", task, done)

    def _refresh_optimization_view(self) -> None:
        for item in self.optim_tree.get_children():
            self.optim_tree.delete(item)
        if self.optimization_result is None:
            return
        for item in self.optimization_result.hours:
            critical_min = (
                float(np.min(item.critical_pressures))
                if item.critical_pressures is not None and len(item.critical_pressures)
                else float("nan")
            )
            self.optim_tree.insert(
                "",
                "end",
                values=(
                    item.hour,
                    f"{item.demand:.4f}",
                    f"{item.objective:.4f}",
                    f"{np.min(item.downstream_pressures):.3f}",
                    f"{np.mean(item.downstream_pressures):.3f}",
                    f"{np.max(item.downstream_pressures):.3f}",
                    f"{critical_min:.3f}",
                ),
            )

    def export_optimization(self) -> None:
        if self.optimization_result is None:
            messagebox.showerror("Error", "Run PSO optimization first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            title="Export Optimization Results",
        )
        if not path:
            return
        try:
            CSVService.save(self.optimization_result.to_dataframe(), path)
            self._set_status(f"Exported optimization results: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))

    def show_optimization_plot(self) -> None:
        if self.optimization_result is None:
            messagebox.showerror("Error", "Run PSO optimization first.")
            return
        self._show_figure(
            PlotFactory.pso_summary(self.optimization_result, self.config),
            "PSO Optimization Summary",
        )

    def show_convergence_dialog(self) -> None:
        if self.optimization_result is None:
            messagebox.showerror("Error", "Run PSO optimization first.")
            return
        max_hour = len(self.optimization_result.hours)
        hour = simpledialog.askinteger(
            "PSO Convergence",
            f"Hour to display (1-{max_hour}):",
            minvalue=1,
            maxvalue=max_hour,
            initialvalue=1,
            parent=self.root,
        )
        if not hour:
            return
        self._show_figure(
            PlotFactory.pso_convergence(self.optimization_result.hours[hour - 1]),
            f"PSO Convergence - Hour {hour}",
        )

    # --------------------------- analysis / hydraulics ---------------------------

    def analyze_downstream(self) -> None:
        if self.data is None or not self.data.schema.point_after_valve_columns:
            messagebox.showerror("Error", "No Point After Valve columns detected.")
            return
        frame = self.data.point_after_valve_data
        stats = frame.apply(pd.to_numeric, errors="coerce").describe().T

        window = tk.Toplevel(self.root)
        window.title("Point After Valve Analysis")
        window.geometry("900x600")
        text = tk.Text(window, font=("Consolas", 10), wrap=tk.NONE)
        text.pack(fill=tk.BOTH, expand=True)
        text.insert(tk.END, stats.to_string())
        text.configure(state=tk.DISABLED)

        ttk.Button(
            window,
            text="Show Boxplot",
            command=lambda: self._show_figure(
                PlotFactory.descriptive_boxplot(frame, "Point After Valve Distribution"),
                "Downstream Distribution",
            ),
        ).pack(pady=8)

    def run_wntr_dialog(self) -> None:
        if not WNTRService.available():
            messagebox.showinfo(
                "WNTR Not Installed",
                "Real hydraulic simulation requires WNTR.\n\nInstall it with:\n\npip install wntr",
            )
            return

        path = filedialog.askopenfilename(
            title="Select EPANET INP File",
            filetypes=[("EPANET INP", "*.inp"), ("All files", "*.*")],
        )
        if not path:
            return

        nodes: Optional[List[str]] = None
        if self.data is not None and self.data.schema.critical_point_columns:
            nodes = self.data.schema.critical_point_columns

        def task() -> pd.DataFrame:
            return WNTRService.simulate_pressures(path, nodes)

        def done(frame: pd.DataFrame) -> None:
            self._set_status(f"WNTR simulation complete: {len(frame)} time steps x {len(frame.columns)} nodes")
            self._show_wntr_results(frame)

        self._run_task("Running real WNTR/EPANET hydraulic simulation...", task, done)

    def _show_wntr_results(self, pressure: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(11, 6))
        for col in pressure.columns[:12]:
            ax.plot(pressure.index, pressure[col], label=col)
        ax.set_xlabel("Hour")
        ax.set_ylabel("Pressure")
        ax.set_title("WNTR / EPANET Pressure Simulation")
        ax.grid(alpha=0.25)
        if len(pressure.columns) <= 12:
            ax.legend(ncol=2)
        fig.tight_layout()
        self._show_figure(fig, "WNTR Simulation")

    # --------------------------- figure window ---------------------------

    def _show_figure(self, fig: plt.Figure, title: str) -> None:
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("1050x720")

        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, window)
        toolbar.update()

        def save_plot() -> None:
            path = filedialog.asksaveasfilename(
                parent=window,
                defaultextension=".png",
                filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
            )
            if path:
                fig.savefig(path, dpi=300, bbox_inches="tight")

        ttk.Button(window, text="Save Plot", command=save_plot).pack(pady=6)

        def close() -> None:
            plt.close(fig)
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close)

    # --------------------------- misc ---------------------------

    def show_about(self) -> None:
        messagebox.showinfo(
            "About",
            "Water Network AI Analyzer V2 Foundation\n\n"
            "Leakage-safe XGBoost regression\n"
            "Data-driven PRV optimization with PSO\n"
            "Critical-point prediction\n"
            "Optional real WNTR/EPANET simulation\n\n"
            "PSO is explicitly a learned surrogate optimizer and is not presented as a hydraulic solver.",
        )

    def _on_close(self) -> None:
        if self._working:
            if not messagebox.askyesno("Exit", "An operation is running. Exit anyway?"):
                return
        plt.close("all")
        self.root.destroy()
