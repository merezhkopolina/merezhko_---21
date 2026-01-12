"""
Програма для імітаційного моделювання випадкових процесів
Курсова робота з дисципліни "Імітаційне моделювання"
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class RandomProcessSimulator:
    """Клас для моделювання випадкових процесів з різними законами розподілу"""
    
    def __init__(self, root):
        """Ініціалізація головного вікна та компонентів"""
        self.root = root
        self.root.title("Імітаційне моделювання випадкових процесів")
        self.root.geometry("1200x800")
        
        # Змінні для зберігання даних
        self.generated_data = None
        self.current_distribution = None
        
        # Створення інтерфейсу
        self.create_widgets()
        
    def create_widgets(self):
        """Створення всіх елементів інтерфейсу"""
        
        # Головний контейнер
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Налаштування сітки
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # === Ліва панель з налаштуваннями ===
        left_panel = ttk.LabelFrame(main_frame, text="Параметри моделювання", padding="10")
        left_panel.grid(row=0, column=0, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Вибір типу розподілу
        ttk.Label(left_panel, text="Тип розподілу:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.dist_var = tk.StringVar(value="uniform")
        distributions = [
            ("Рівномірний", "uniform"),
            ("Нормальний (Гаусса)", "normal"),
            ("Експоненціальний", "exponential")
        ]
        
        for i, (text, value) in enumerate(distributions):
            ttk.Radiobutton(left_panel, text=text, variable=self.dist_var, 
                          value=value, command=self.on_distribution_change).grid(
                          row=i+1, column=0, sticky=tk.W, pady=2)
        
        # Параметри розподілу
        self.params_frame = ttk.Frame(left_panel)
        self.params_frame.grid(row=4, column=0, sticky=(tk.W, tk.E), pady=10)
        
        # Параметри для рівномірного розподілу
        self.uniform_frame = ttk.Frame(self.params_frame)
        ttk.Label(self.uniform_frame, text="Мінімум (a):").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.param_a = ttk.Entry(self.uniform_frame, width=15)
        self.param_a.insert(0, "0")
        self.param_a.grid(row=0, column=1, pady=2, padx=5)
        
        ttk.Label(self.uniform_frame, text="Максимум (b):").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.param_b = ttk.Entry(self.uniform_frame, width=15)
        self.param_b.insert(0, "10")
        self.param_b.grid(row=1, column=1, pady=2, padx=5)
        
        # Параметри для нормального розподілу
        self.normal_frame = ttk.Frame(self.params_frame)
        ttk.Label(self.normal_frame, text="Математичне сподівання (μ):").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.param_mu = ttk.Entry(self.normal_frame, width=15)
        self.param_mu.insert(0, "0")
        self.param_mu.grid(row=0, column=1, pady=2, padx=5)
        
        ttk.Label(self.normal_frame, text="Стандартне відхилення (σ):").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.param_sigma = ttk.Entry(self.normal_frame, width=15)
        self.param_sigma.insert(0, "1")
        self.param_sigma.grid(row=1, column=1, pady=2, padx=5)
        
        # Параметри для експоненціального розподілу
        self.exponential_frame = ttk.Frame(self.params_frame)
        ttk.Label(self.exponential_frame, text="Інтенсивність (λ):").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.param_lambda = ttk.Entry(self.exponential_frame, width=15)
        self.param_lambda.insert(0, "1")
        self.param_lambda.grid(row=0, column=1, pady=2, padx=5)
        
        # Показуємо параметри для рівномірного розподілу за замовчуванням
        self.uniform_frame.pack()
        
        # Обсяг вибірки
        ttk.Label(left_panel, text="Обсяг вибірки (N):").grid(row=5, column=0, sticky=tk.W, pady=(10, 5))
        self.sample_size = ttk.Entry(left_panel, width=15)
        self.sample_size.insert(0, "1000")
        self.sample_size.grid(row=6, column=0, sticky=tk.W, pady=5)
        
        # Кнопки управління
        button_frame = ttk.Frame(left_panel)
        button_frame.grid(row=7, column=0, pady=20)
        
        ttk.Button(button_frame, text="Згенерувати", 
                  command=self.generate_data).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Очистити", 
                  command=self.clear_data).pack(side=tk.LEFT, padx=5)
        
        # === Панель статистики ===
        stats_frame = ttk.LabelFrame(left_panel, text="Статистика", padding="10")
        stats_frame.grid(row=8, column=0, sticky=(tk.W, tk.E), pady=10)
        
        self.stats_text = tk.Text(stats_frame, height=6, width=25, state=tk.DISABLED)
        self.stats_text.pack()
        
        # === Права панель з графіком ===
        plot_frame = ttk.LabelFrame(main_frame, text="Візуалізація", padding="10")
        plot_frame.grid(row=0, column=1, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)
        
        # Створення фігури matplotlib
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Значення")
        self.ax.set_ylabel("Щільність")
        self.ax.set_title("Гістограма розподілу")
        self.ax.grid(True, alpha=0.3)
        
        # Вбудовування графіка в tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
    def on_distribution_change(self):
        """Обробник зміни типу розподілу"""
        # Очищаємо попередні параметри
        for widget in self.params_frame.winfo_children():
            widget.pack_forget()
        
        # Показуємо відповідні параметри
        dist_type = self.dist_var.get()
        if dist_type == "uniform":
            self.uniform_frame.pack()
        elif dist_type == "normal":
            self.normal_frame.pack()
        elif dist_type == "exponential":
            self.exponential_frame.pack()
    
    def generate_uniform(self, a, b, n):
        """
        Генерація рівномірного розподілу
        Формула: x = a + (b - a) * random()
        """
        return np.random.uniform(a, b, n)
    
    def generate_normal(self, mu, sigma, n):
        """
        Генерація нормального розподілу через перетворення Бокса-Мюллера
        """
        # Генеруємо n/2 пар (або n+1 якщо n непарне)
        pairs_needed = (n + 1) // 2
        u1 = np.random.uniform(0, 1, pairs_needed)
        u2 = np.random.uniform(0, 1, pairs_needed)
        
        # Перетворення Бокса-Мюллера
        z0 = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        z1 = np.sqrt(-2 * np.log(u1)) * np.sin(2 * np.pi * u2)
        
        # Об'єднуємо та масштабуємо
        z = np.concatenate([z0, z1])
        z = z[:n]  # Беремо потрібну кількість
        
        # Перетворюємо до потрібного розподілу
        return mu + sigma * z
    
    def generate_exponential(self, lambda_param, n):
        """
        Генерація експоненціального розподілу
        Формула: x = -ln(random()) / λ
        """
        u = np.random.uniform(0, 1, n)
        return -np.log(u) / lambda_param
    
    def theoretical_pdf_uniform(self, x, a, b):
        """Теоретична щільність для рівномірного розподілу"""
        return np.where((x >= a) & (x <= b), 1 / (b - a), 0)
    
    def theoretical_pdf_normal(self, x, mu, sigma):
        """Теоретична щільність для нормального розподілу"""
        return (1 / (sigma * np.sqrt(2 * np.pi))) * \
               np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    
    def theoretical_pdf_exponential(self, x, lambda_param):
        """Теоретична щільність для експоненціального розподілу"""
        return np.where(x >= 0, lambda_param * np.exp(-lambda_param * x), 0)
    
    def validate_inputs(self):
        """Валідація введених користувачем даних"""
        try:
            n = int(self.sample_size.get())
            if n < 100 or n > 100000:
                raise ValueError("Обсяг вибірки має бути від 100 до 100000")
            
            dist_type = self.dist_var.get()
            
            if dist_type == "uniform":
                a = float(self.param_a.get())
                b = float(self.param_b.get())
                if a >= b:
                    raise ValueError("Мінімум (a) має бути менше максимуму (b)")
                return dist_type, n, {"a": a, "b": b}
            
            elif dist_type == "normal":
                mu = float(self.param_mu.get())
                sigma = float(self.param_sigma.get())
                if sigma <= 0:
                    raise ValueError("Стандартне відхилення (σ) має бути більше 0")
                return dist_type, n, {"mu": mu, "sigma": sigma}
            
            elif dist_type == "exponential":
                lambda_param = float(self.param_lambda.get())
                if lambda_param <= 0:
                    raise ValueError("Інтенсивність (λ) має бути більше 0")
                return dist_type, n, {"lambda": lambda_param}
        
        except ValueError as e:
            if "could not convert" in str(e) or "invalid literal" in str(e):
                messagebox.showerror("Помилка", "Будь ласка, введіть коректні числові значення")
            else:
                messagebox.showerror("Помилка", str(e))
            return None
    
    def generate_data(self):
        """Генерація даних відповідно до вибраного розподілу"""
        validation_result = self.validate_inputs()
        if validation_result is None:
            return
        
        dist_type, n, params = validation_result
        self.current_distribution = dist_type
        
        try:
            # Генерація даних
            if dist_type == "uniform":
                self.generated_data = self.generate_uniform(params["a"], params["b"], n)
                self.plot_distribution(params["a"], params["b"], None, None, None)
            
            elif dist_type == "normal":
                self.generated_data = self.generate_normal(params["mu"], params["sigma"], n)
                self.plot_distribution(None, None, params["mu"], params["sigma"], None)
            
            elif dist_type == "exponential":
                self.generated_data = self.generate_exponential(params["lambda"], n)
                self.plot_distribution(None, None, None, None, params["lambda"])
            
            # Оновлення статистики
            self.update_statistics()
        
        except Exception as e:
            messagebox.showerror("Помилка", f"Помилка при генерації даних: {str(e)}")
    
    def plot_distribution(self, a, b, mu, sigma, lambda_param):
        """Побудова гістограми та теоретичної кривої"""
        self.ax.clear()
        
        if self.generated_data is None or len(self.generated_data) == 0:
            return
        
        # Побудова гістограми
        n_bins = min(50, int(np.sqrt(len(self.generated_data))))
        counts, bins, patches = self.ax.hist(self.generated_data, bins=n_bins, 
                                            density=True, alpha=0.7, 
                                            color='skyblue', edgecolor='black',
                                            label='Гістограма вибірки')
        
        # Побудова теоретичної кривої
        x_min, x_max = self.generated_data.min(), self.generated_data.max()
        x_range = x_max - x_min
        x_theory = np.linspace(x_min - 0.1 * x_range, x_max + 0.1 * x_range, 1000)
        
        if self.current_distribution == "uniform":
            y_theory = self.theoretical_pdf_uniform(x_theory, a, b)
            self.ax.set_title(f"Рівномірний розподіл (a={a:.2f}, b={b:.2f})")
        
        elif self.current_distribution == "normal":
            y_theory = self.theoretical_pdf_normal(x_theory, mu, sigma)
            self.ax.set_title(f"Нормальний розподіл (μ={mu:.2f}, σ={sigma:.2f})")
        
        elif self.current_distribution == "exponential":
            y_theory = self.theoretical_pdf_exponential(x_theory, lambda_param)
            self.ax.set_title(f"Експоненціальний розподіл (λ={lambda_param:.2f})")
        
        self.ax.plot(x_theory, y_theory, 'r-', linewidth=2, label='Теоретична щільність')
        
        self.ax.set_xlabel("Значення")
        self.ax.set_ylabel("Щільність")
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        
        self.canvas.draw()
    
    def update_statistics(self):
        """Оновлення статистичних показників"""
        if self.generated_data is None or len(self.generated_data) == 0:
            return
        
        # Розрахунок статистики
        mean = np.mean(self.generated_data)
        variance = np.var(self.generated_data)
        std_dev = np.std(self.generated_data)
        
        # Оновлення текстового поля
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        stats_info = f"Математичне сподівання:\n{mean:.6f}\n\n"
        stats_info += f"Дисперсія:\n{variance:.6f}\n\n"
        stats_info += f"Сер. кв. відхилення:\n{std_dev:.6f}"
        self.stats_text.insert(1.0, stats_info)
        self.stats_text.config(state=tk.DISABLED)
    
    def clear_data(self):
        """Очищення даних та графіків"""
        self.generated_data = None
        self.current_distribution = None
        
        self.ax.clear()
        self.ax.set_xlabel("Значення")
        self.ax.set_ylabel("Щільність")
        self.ax.set_title("Гістограма розподілу")
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw()
        
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.config(state=tk.DISABLED)


def main():
    """Головна функція програми"""
    root = tk.Tk()
    app = RandomProcessSimulator(root)
    root.mainloop()


if __name__ == "__main__":
    main()

