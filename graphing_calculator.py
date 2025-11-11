import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import pandas as pd

# Configuración de gráficos

plt.rcParams['figure.figsize'] = (9,6)
plt.rcParams['font.size'] = 12

# Funciones auxiliares

def parse_function(expr_str, symbols=(sp.Symbol('x'),)):
    """Convierte un string como 'sin(x) + x**2' en función numpy."""
    try:
        expr = sp.sympify(expr_str)
    except Exception as e:
        raise ValueError(f"Error al parsear la expresión: {e}")
    f = sp.lambdify(symbols,expr,modules=["numpy","math"])
    return expr, f

# Graficar una o varias funciones

def plot_functions(func_strs, x_min=-10, x_max=10,points= 1000, labels=None, colors=None, show_grid=True, title="Graph"):
    xs = np.linspace(x_min,x_max,points)
    fig, ax = plt.subplots()
    for i, s in enumerate(func_strs):
        expr, f = parse_function(s)
        ys = f(xs)
        lab = labels[i] if labels and i < len(labels) else s
        ax.plot(xs, ys, label=lab)
    if show_grid:
        ax.grid(True,alpha=0.3)
    ax.axhline(0, color='black', linewidth=0.6)
    ax.axvline(0, color='black', linewidth=0.6)
    ax.set_xlim(x_min,x_max)
    ax.set_title(title)
    ax.legend()
    plt.show()

# Tabla de (x,y)

def table_for_function(func_str, x_values):
    expr, f = parse_function(func_str)
    xs = np.array(x_values, dtype=float)
    ys = f(xs)
    df = pd.DataFrame({"x":xs, "y": ys})
    print(df)
    return df

# Sombreado por encima / debajo de una función

def plot_with_shading(func_str, x_min=-10, x_max=10, shade="above", level=None, points=1000, title=None):
    xs = np.linspace(x_min,x_max, points)
    expr, f = parse_function(func_str)
    ys = f(xs)
    if level is None:
        boundary = ys
    else:
        boundary = ys + level
    
    fig, ax = plt.subplots()
    ax.plot(xs,ys,label=func_str)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='black', linewidth=0.6)
    ax.axvline(0, color='black', linewidth=0.6)

    if shade == "above":
        ax.fill_between(xs, boundary, np.max(boundary)+10, where=np.ones_like(xs, dtype=bool), alpha=0.2)
    else:
        ax.fill_between(xs,boundary, np.min(boundary)-10, where=np.ones_like(xs, dtype=bool), alpha=0.2)

    ax.set_xlim(x_min, x_max)
    if title is None:
        title = f"Sombreado {'por encima' if shade=='above' else 'por debajo'} de {func_str}" 
    ax.set_title(title)
    ax.legend()
    plt.show()

# Sistema de ecuaciones en X, Y

def solve_and_plot_system(eqs, var_symbols=('x','y'), x_min=-10, x_max=10, points=600, title="Sistema"):
    if len(eqs) != 2:
        raise ValueError("Solo se soportan sistemas de 2 ecuaciones.")
    sx, sy = var_symbols
    X, Y = sp.symbols((sx,sy))
    sym_eqs = [sp.sympify(e) for e in eqs]
    sol = sp.solve(sym_eqs, (X,Y), dict=True)

    xs = np.linspace(x_min, x_max, points)
    ys = np.linspace(x_min, x_max, points)
    Xgrid, Ygrid = np.meshgrid(xs, ys)
    Z1 = sp.lambdify((X,Y), sym_eqs[0], modules=["numpy","math"])(Xgrid,Ygrid)
    Z2 = sp.lambdify((X, Y), sym_eqs[1], modules=["numpy", "math"])(Xgrid, Ygrid)

    fig, ax = plt.subplots()
    CS1 = ax.contour(xs, ys, Z1, levels=[0], colors='C0')
    CS2 = ax.contour(xs, ys, Z2, levels=[0], colors='C1')
    ax.clabel(CS1, inline=True, fontsize=10)
    ax.clabel(CS2, inline=True, fontsize=10)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='black', linewidth=0.6)
    ax.axvline(0, color='black', linewidth=0.6)

    print("Soluciones simbólicas:", sol)
    for s in sol:
        try:
            sxv = float(s[X])
            syv = float(s[Y])
            ax.plot(sxv, syv, 'ro')
            ax.annotate(f"({sxv:.3g},{syv:.3g})",(sxv,syv))
        except Exception:
            pass
    plt.show()
    return sol

# Ecuaciones cuadráticas

def solve_quadratic(a,b,c,plot_range=(-10,10),draw=True):
    a = float(a); b = float(b) ; c = float(c)
    disc = b**2 - 4*a*c
    if a == 0:
        if b == 0:
            return None, "No es una ecuación (a=b=0)"
        root = -c/b
        roots = [root]
    else:
        if disc > 0:
            r1 = (-b + np.sqrt(disc)) / (2*a)
            r2 = (-b - np.sqrt(disc)) / (2*a)
            roots = [r1, r2]
        elif disc == 0:
            r = -b / (2*a)
            roots = [r]
        else:
            r1 = complex(-b/(2*a), np.sqrt(-disc)/(2*a))
            r2 = complex(-b/(2*a), -np.sqrt(-disc)/(2*a))
            roots = [r1,r2]
    if draw:
        xs = np.linspace(plot_range[0], plot_range[1], 400)
        ys = a*xs**2 + b*xs * c
        fig, ax = plt.subplots()
        ax.plot(xs,ys,label=f"{a}x² + {b}x + {c}")
        ax.axhline(0,color='black',linewidth=0.6)
        for r in roots:
            if isinstance(r,complex):
                continue
            ax.plot(r,0,'ro')
            ax.annotate(f"{r:.4g}", (r,0))
        ax.grid(True,alpha=0.3)
        ax.set_title("Ecuación cuadrática y raíces")
        ax.legend()
        plt.show()
    return roots

# Zoon en una función

def zoom_plot(func_str, x_center=0, span=5, points=1000, title=None):
    x_min = x_center - span
    x_max = x_center + span
    plot_functions([func_str], x_min=x_min, x_max=x_max, points=points, title=title or f"Zoom en {func_str}")

# Guardar gráfico

def save_plot(func_strs, filename="plot.png", x_min=-10, x_max=10, points=1000, title="Saved plot"):
    xs = np.linspace(x_min, x_max, points)
    fig, ax = plt.subplots()
    for s in func_strs:
        expr, f = parse_function(s)
        ys = f(xs)
        ax.plot(xs, ys, label=s)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(x_min, x_max)
    ax.set_title(title)
    ax.legend()
    fig.savefig(filename, dpi=150)
    print(f"Guardado en {filename}")

# Ejemplos de uso

if __name__ == "__main__":
    # Graficar varias funciones
    plot_functions(["sin(x)", "0.5*x + 1", "x**2 - 4"], x_min=-6, x_max=6, labels=["sin(x)","0.5x+1","x^2-4"])

    # Tabla de valores
    table_for_function("sin(x) + x/2", np.linspace(-3,3,7))

    # Sombreado por debajo
    plot_with_shading("0.5*x + 1", x_min=-6, x_max=6, shade="below")

    # Sistemas de ecuaciones
    solve_and_plot_system(["x + y - 2", "x - y"], x_min=-3, x_max=3)

    # Resolver cuadrática
    print("Raíces cuadrática 1:", solve_quadratic(1,-3,2))
    print("Raíces cuadrática 2:", solve_quadratic(1,0,1))

    #Zoom de función
    zoom_plot("sin(x)/x", x_center=0, span=8, title="Zoom en sinc(x)")