import json
import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from PIL import Image, ImageTk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def resource_path(relative_path: str) -> str:
    """Return the correct path when running from Python or from PyInstaller .exe."""
    try:
        base_path = sys._MEIPASS  # type: ignore[attr-defined]
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def load_config() -> dict:
    default_config = {
        "student_name": "Adam Lahlal",
        "teacher_name": "Dr. EL MKHALET MOUNA",
        "school_name": "EMSI",
        "app_title": "Smart Application in Artificial Intelligence and Machine Learning",
    }
    # Load config both in normal Python execution and inside the PyInstaller .exe
    possible_paths = [
        os.path.join(os.path.dirname(sys.executable), "config.json"),
        resource_path("config.json"),
        "config.json",
    ]
    for config_path in possible_paths:
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    default_config.update(json.load(f))
                break
            except Exception:
                pass
    return default_config


class PlotFrame(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.canvas = None

    def show_figure(self, fig: Figure):
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)


class ControlPanel(ttk.Frame):
    def __init__(self, master, title: str):
        super().__init__(master, padding=12)
        ttk.Label(self, text=title, font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 10))
        self.entries = {}

    def add_entry(self, label: str, key: str, default: str):
        frame = ttk.Frame(self)
        frame.pack(fill="x", pady=4)
        ttk.Label(frame, text=label).pack(anchor="w")
        entry = ttk.Entry(frame)
        entry.insert(0, default)
        entry.pack(fill="x")
        self.entries[key] = entry
        return entry

    def get_float(self, key: str) -> float:
        return float(self.entries[key].get().replace(",", "."))

    def get_int(self, key: str) -> int:
        return int(float(self.entries[key].get().replace(",", ".")))


class SmartAIApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.config_data = load_config()
        self.title(self.config_data["app_title"])
        self.geometry("1280x780")
        self.minsize(1050, 650)
        self.configure(bg="#f4f6f8")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=[12, 7])
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=7)
        style.configure("TLabel", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 12))

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.create_home_tab()
        self.create_regression_tab()
        self.create_clustering_tab()
        self.create_random_forest_tab()
        self.create_timeseries_tab()
        self.create_neural_network_tab()
        self.create_cross_validation_tab()

    def create_split_tab(self, title: str):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text=title)
        tab.columnconfigure(0, weight=0)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)
        left = ttk.Frame(tab, width=300)
        left.grid(row=0, column=0, sticky="nsw")
        right = PlotFrame(tab)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        return tab, left, right

    def show_error(self, exc: Exception):
        messagebox.showerror("Erreur", f"Une erreur est survenue :\n{exc}")

    def create_home_tab(self):
        tab = ttk.Frame(self.notebook, padding=30)
        self.notebook.add(tab, text="Accueil")

        logo_path = resource_path("assets/logo_emsi.png")
        if os.path.exists(logo_path):
            try:
                image = Image.open(logo_path)
                image.thumbnail((180, 120))
                self.logo_img = ImageTk.PhotoImage(image)
                ttk.Label(tab, image=self.logo_img).pack(pady=(10, 15))
            except Exception:
                ttk.Label(tab, text=self.config_data["school_name"], font=("Segoe UI", 28, "bold")).pack(pady=(10, 15))
        else:
            ttk.Label(tab, text=self.config_data["school_name"], font=("Segoe UI", 28, "bold")).pack(pady=(10, 15))

        ttk.Label(tab, text=self.config_data["app_title"], style="Title.TLabel").pack(pady=10)
        ttk.Label(tab, text="Application Desktop IA / Machine Learning", style="Subtitle.TLabel").pack(pady=5)
        ttk.Label(tab, text=f"Professeur : {self.config_data['teacher_name']}", style="Subtitle.TLabel").pack(pady=5)
        ttk.Label(tab, text=f"Étudiant : {self.config_data['student_name']}", style="Subtitle.TLabel").pack(pady=5)

        description = (
            "Cette application présente une plateforme d'analyse intelligente avec plusieurs modules :\n"
            "Régression, Clustering, Random Forest, Séries temporelles, Réseaux de neurones et Validation croisée.\n\n"
            "Les données sont générées automatiquement avec une fonction Random entre Minimum et Maximum."
        )
        ttk.Label(tab, text=description, justify="center", font=("Segoe UI", 11)).pack(pady=25)

    def create_regression_tab(self):
        _, left, plot = self.create_split_tab("Régression")
        controls = ControlPanel(left, "Régression linéaire")
        controls.pack(fill="y")
        controls.add_entry("Nombre de points", "n", "120")
        controls.add_entry("Minimum X", "xmin", "0")
        controls.add_entry("Maximum X", "xmax", "100")
        controls.add_entry("Minimum Y", "ymin", "0")
        controls.add_entry("Maximum Y", "ymax", "200")

        result = tk.Text(controls, height=12, width=36)
        result.pack(fill="x", pady=10)

        def run():
            try:
                n = controls.get_int("n")
                xmin, xmax = controls.get_float("xmin"), controls.get_float("xmax")
                ymin, ymax = controls.get_float("ymin"), controls.get_float("ymax")
                rng = np.random.default_rng()
                x = rng.uniform(xmin, xmax, n).reshape(-1, 1)
                y_random = rng.uniform(ymin, ymax, n)
                y = 0.65 * x.ravel() + 0.35 * y_random

                model = LinearRegression()
                model.fit(x, y)
                y_pred = model.predict(x)
                r2 = model.score(x, y)
                a = model.coef_[0]
                b = model.intercept_

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.scatter(x, y, label="Données random")
                order = np.argsort(x.ravel())
                ax.plot(x.ravel()[order], y_pred[order], label="Droite de régression")
                ax.set_title("Régression linéaire")
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig.tight_layout()
                plot.show_figure(fig)

                result.delete("1.0", tk.END)
                result.insert(tk.END, "Résultats de la régression\n")
                result.insert(tk.END, f"Coefficient a : {a:.4f}\n")
                result.insert(tk.END, f"Coefficient b : {b:.4f}\n")
                result.insert(tk.END, f"Équation : y = {a:.4f}x + {b:.4f}\n")
                result.insert(tk.END, f"Score R² : {r2:.4f}\n")
            except Exception as exc:
                self.show_error(exc)

        ttk.Button(controls, text="Générer et analyser", command=run).pack(fill="x", pady=5)
        run()

    def create_clustering_tab(self):
        _, left, plot = self.create_split_tab("Clustering")
        controls = ControlPanel(left, "Clustering K-Means")
        controls.pack(fill="y")
        controls.add_entry("Nombre de points", "n", "300")
        controls.add_entry("Minimum X1", "xmin", "-10")
        controls.add_entry("Maximum X1", "xmax", "10")
        controls.add_entry("Minimum X2", "ymin", "-10")
        controls.add_entry("Maximum X2", "ymax", "10")
        controls.add_entry("Nombre de clusters K", "k", "3")

        result = tk.Text(controls, height=12, width=36)
        result.pack(fill="x", pady=10)

        def run():
            try:
                n = controls.get_int("n")
                k = controls.get_int("k")
                xmin, xmax = controls.get_float("xmin"), controls.get_float("xmax")
                ymin, ymax = controls.get_float("ymin"), controls.get_float("ymax")
                rng = np.random.default_rng()
                centers = np.column_stack((rng.uniform(xmin, xmax, k), rng.uniform(ymin, ymax, k)))
                x, _ = make_blobs(n_samples=n, centers=centers, cluster_std=1.2, random_state=None)

                model = KMeans(n_clusters=k, n_init=10, random_state=42)
                labels = model.fit_predict(x)
                score = silhouette_score(x, labels) if k > 1 else 0

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                scatter = ax.scatter(x[:, 0], x[:, 1], c=labels)
                ax.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], marker="X", s=180, label="Centres")
                ax.set_title("Clustering K-Means")
                ax.set_xlabel("X1")
                ax.set_ylabel("X2")
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig.tight_layout()
                plot.show_figure(fig)

                result.delete("1.0", tk.END)
                result.insert(tk.END, "Résultats du clustering\n")
                result.insert(tk.END, f"Nombre de clusters : {k}\n")
                result.insert(tk.END, f"Score silhouette : {score:.4f}\n\n")
                result.insert(tk.END, "Centres des clusters :\n")
                for i, center in enumerate(model.cluster_centers_, start=1):
                    result.insert(tk.END, f"Cluster {i}: ({center[0]:.2f}, {center[1]:.2f})\n")
            except Exception as exc:
                self.show_error(exc)

        ttk.Button(controls, text="Appliquer K-Means", command=run).pack(fill="x", pady=5)
        run()

    def create_random_forest_tab(self):
        _, left, plot = self.create_split_tab("Random Forest")
        controls = ControlPanel(left, "Random Forest")
        controls.pack(fill="y")
        controls.add_entry("Nombre de données", "n", "400")
        controls.add_entry("Nombre d'arbres", "trees", "100")
        controls.add_entry("Taille test %", "test", "25")

        result = tk.Text(controls, height=14, width=36)
        result.pack(fill="x", pady=10)

        def run():
            try:
                n = controls.get_int("n")
                trees = controls.get_int("trees")
                test_size = controls.get_float("test") / 100
                x, y = make_classification(
                    n_samples=n,
                    n_features=5,
                    n_informative=3,
                    n_redundant=0,
                    n_classes=3,
                    random_state=42,
                )
                x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=42)
                model = RandomForestClassifier(n_estimators=trees, random_state=42)
                model.fit(x_train, y_train)
                y_pred = model.predict(x_test)

                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
                rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
                f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
                cm = confusion_matrix(y_test, y_pred)

                fig = Figure(figsize=(9, 5), dpi=100)
                ax1 = fig.add_subplot(121)
                ax1.bar([f"X{i+1}" for i in range(len(model.feature_importances_))], model.feature_importances_)
                ax1.set_title("Importance des variables")
                ax1.set_ylabel("Importance")
                ax1.grid(True, alpha=0.3)

                ax2 = fig.add_subplot(122)
                image = ax2.imshow(cm)
                ax2.set_title("Matrice de confusion")
                ax2.set_xlabel("Prédiction")
                ax2.set_ylabel("Valeur réelle")
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax2.text(j, i, str(cm[i, j]), ha="center", va="center")
                fig.colorbar(image, ax=ax2, fraction=0.046, pad=0.04)
                fig.tight_layout()
                plot.show_figure(fig)

                result.delete("1.0", tk.END)
                result.insert(tk.END, "Métriques de performance\n")
                result.insert(tk.END, f"Accuracy : {acc:.4f}\n")
                result.insert(tk.END, f"Precision : {prec:.4f}\n")
                result.insert(tk.END, f"Recall : {rec:.4f}\n")
                result.insert(tk.END, f"F1-score : {f1:.4f}\n\n")
                result.insert(tk.END, "Importance des variables :\n")
                for i, importance in enumerate(model.feature_importances_, start=1):
                    result.insert(tk.END, f"X{i}: {importance:.4f}\n")
            except Exception as exc:
                self.show_error(exc)

        ttk.Button(controls, text="Entraîner le modèle", command=run).pack(fill="x", pady=5)
        run()

    def create_timeseries_tab(self):
        _, left, plot = self.create_split_tab("Séries temporelles")
        controls = ControlPanel(left, "Série temporelle")
        controls.pack(fill="y")
        controls.add_entry("Nombre de périodes", "n", "150")
        controls.add_entry("Valeur minimum", "min", "10")
        controls.add_entry("Valeur maximum", "max", "100")
        controls.add_entry("Prédictions futures", "future", "25")

        result = tk.Text(controls, height=12, width=36)
        result.pack(fill="x", pady=10)

        def run():
            try:
                n = controls.get_int("n")
                vmin = controls.get_float("min")
                vmax = controls.get_float("max")
                future = controls.get_int("future")
                rng = np.random.default_rng()
                t = np.arange(n)
                seasonal = 10 * np.sin(t / 6)
                trend = np.linspace(vmin, vmax, n)
                noise = rng.normal(0, (vmax - vmin) * 0.05, n)
                values = trend + seasonal + noise

                model = LinearRegression()
                model.fit(t.reshape(-1, 1), values)
                future_t = np.arange(n, n + future)
                future_values = model.predict(future_t.reshape(-1, 1))
                fitted = model.predict(t.reshape(-1, 1))
                rmse = np.sqrt(mean_squared_error(values, fitted))

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.plot(t, values, label="Série temporelle")
                ax.plot(t, fitted, label="Tendance apprise")
                ax.plot(future_t, future_values, label="Prévision future")
                ax.axvline(n - 1, linestyle="--", alpha=0.7)
                ax.set_title("Analyse et prévision de série temporelle")
                ax.set_xlabel("Temps")
                ax.set_ylabel("Valeur")
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig.tight_layout()
                plot.show_figure(fig)

                result.delete("1.0", tk.END)
                result.insert(tk.END, "Résultats série temporelle\n")
                result.insert(tk.END, f"Périodes analysées : {n}\n")
                result.insert(tk.END, f"Prévisions futures : {future}\n")
                result.insert(tk.END, f"Erreur RMSE : {rmse:.4f}\n")
            except Exception as exc:
                self.show_error(exc)

        ttk.Button(controls, text="Prévoir", command=run).pack(fill="x", pady=5)
        run()

    def create_neural_network_tab(self):
        _, left, plot = self.create_split_tab("Réseaux de neurones")
        controls = ControlPanel(left, "Réseau de neurones")
        controls.pack(fill="y")
        controls.add_entry("Nombre de données", "n", "250")
        controls.add_entry("Minimum X", "xmin", "-10")
        controls.add_entry("Maximum X", "xmax", "10")
        controls.add_entry("Nombre de neurones", "neurons", "20")
        controls.add_entry("Nombre d'itérations", "iter", "800")

        result = tk.Text(controls, height=12, width=36)
        result.pack(fill="x", pady=10)

        def run():
            try:
                n = controls.get_int("n")
                xmin, xmax = controls.get_float("xmin"), controls.get_float("xmax")
                neurons = controls.get_int("neurons")
                max_iter = controls.get_int("iter")
                rng = np.random.default_rng()
                x = rng.uniform(xmin, xmax, n).reshape(-1, 1)
                y = np.sin(x.ravel()) * 20 + 0.4 * (x.ravel() ** 2) + rng.normal(0, 2, n)

                x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)
                model = MLPRegressor(hidden_layer_sizes=(neurons, neurons), max_iter=max_iter, random_state=42)
                model.fit(x_train, y_train)
                y_pred = model.predict(x_test)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))

                xs = np.linspace(xmin, xmax, 200).reshape(-1, 1)
                ys_pred = model.predict(xs)

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.scatter(x, y, label="Données réelles", alpha=0.7)
                ax.plot(xs, ys_pred, label="Prédiction réseau de neurones")
                ax.set_title("Réseau de neurones - relation non linéaire")
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig.tight_layout()
                plot.show_figure(fig)

                result.delete("1.0", tk.END)
                result.insert(tk.END, "Résultats réseau de neurones\n")
                result.insert(tk.END, f"Architecture : ({neurons}, {neurons})\n")
                result.insert(tk.END, f"Itérations max : {max_iter}\n")
                result.insert(tk.END, f"Erreur RMSE : {rmse:.4f}\n")
            except Exception as exc:
                self.show_error(exc)

        ttk.Button(controls, text="Entraîner réseau", command=run).pack(fill="x", pady=5)
        run()

    def create_cross_validation_tab(self):
        _, left, plot = self.create_split_tab("Validation croisée")
        controls = ControlPanel(left, "Validation croisée")
        controls.pack(fill="y")
        controls.add_entry("Nombre de données", "n", "350")
        controls.add_entry("Nombre de folds", "folds", "5")

        result = tk.Text(controls, height=16, width=36)
        result.pack(fill="x", pady=10)

        def run():
            try:
                n = controls.get_int("n")
                folds = controls.get_int("folds")
                x, y = make_classification(
                    n_samples=n,
                    n_features=6,
                    n_informative=4,
                    n_redundant=0,
                    n_classes=3,
                    random_state=7,
                )
                models = {
                    "Random Forest": RandomForestClassifier(n_estimators=80, random_state=42),
                    "Réseau NN": MLPClassifier(hidden_layer_sizes=(25,), max_iter=600, random_state=42),
                    "SVM": SVC(kernel="rbf", gamma="scale"),
                    "Arbre décision": DecisionTreeClassifier(random_state=42),
                }
                means = []
                all_scores = {}
                for name, model in models.items():
                    scores = cross_val_score(model, x, y, cv=folds, scoring="accuracy")
                    all_scores[name] = scores
                    means.append(scores.mean())

                best_index = int(np.argmax(means))
                best_model = list(models.keys())[best_index]

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.bar(list(models.keys()), means)
                ax.set_ylim(0, 1)
                ax.set_title("Comparaison des modèles par validation croisée")
                ax.set_ylabel("Accuracy moyenne")
                ax.grid(True, axis="y", alpha=0.3)
                ax.tick_params(axis="x", rotation=20)
                fig.tight_layout()
                plot.show_figure(fig)

                result.delete("1.0", tk.END)
                result.insert(tk.END, "Résultats validation croisée\n")
                result.insert(tk.END, f"Nombre de folds : {folds}\n\n")
                for name, scores in all_scores.items():
                    result.insert(tk.END, f"{name}\n")
                    result.insert(tk.END, f"Score moyen : {scores.mean():.4f}\n")
                    result.insert(tk.END, f"Écart-type : {scores.std():.4f}\n\n")
                result.insert(tk.END, f"Meilleur modèle : {best_model}\n")
            except Exception as exc:
                self.show_error(exc)

        ttk.Button(controls, text="Comparer les modèles", command=run).pack(fill="x", pady=5)
        run()


if __name__ == "__main__":
    app = SmartAIApp()
    app.mainloop()
