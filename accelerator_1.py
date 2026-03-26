import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =========================================================
# PARÂMETROS DO SISTEMA
# =========================================================
m = 10.0          # massa do carrinho [kg]
k = 100.0         # constante elástica equivalente [N/m]--> tipico eslastico de academia
x0 = 5.0          # alongamento inicial do elástico [m]

mu = 0.02         # coeficiente de atrito Coulomb [-]
c = 2.0           # atrito viscoso [N.s/m]
g = 9.81          # gravidade [m/s²]

# tempo total de simulação
t_final = 0.54

# condição inicial
s_init = 0.0      # posição inicial [m]
v_init = 0.0      # velocidade inicial [m/s]

# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================
def elastic_force(s: float) -> float:
    """
    Força do elástico.
    Enquanto s < x0, o elástico ainda está tracionado.
    Quando s >= x0, considera-se que o elástico relaxou e não traciona mais.
    """
    stretch = x0 - s
    return k * stretch if stretch > 0 else 0.0


def coulomb_friction(v: float, ext_force: float) -> float:
    """
    Modelo simples de atrito Coulomb.
    - Se o sistema estiver praticamente parado e a força externa for pequena,
      o atrito pode equilibrar e impedir movimento.
    - Caso contrário, o atrito se opõe ao movimento.
    """
    f_c = mu * m * g
    v_tol = 1e-6

    if abs(v) < v_tol:
        # Se a força externa não vence o atrito estático simplificado,
        # o sistema permanece parado.
        if abs(ext_force) <= f_c:
            return -ext_force
        else:
            return -f_c * np.sign(ext_force)

    return -f_c * np.sign(v)


def rhs(t: float, y: np.ndarray) -> list[float]:
    """
    Sistema de EDOs:
        y[0] = s
        y[1] = v
    """
    s, v = y

    f_el = elastic_force(s)
    f_fric = coulomb_friction(v, f_el)
    f_visc = -c * v

    f_total = f_el + f_fric + f_visc
    a = f_total / m

    return [v, a]


# =========================================================
# SOLUÇÃO NUMÉRICA
# =========================================================
t_eval = np.linspace(0, t_final, 2000)

sol = solve_ivp(
    rhs,
    t_span=(0.0, t_final),
    y0=[s_init, v_init],
    t_eval=t_eval,
    method="RK45",
    rtol=1e-8,
    atol=1e-10
)

t = sol.t
s = sol.y[0]
v = sol.y[1]

# aceleração calculada ponto a ponto
a = np.zeros_like(t)
f_el_array = np.zeros_like(t)

for i in range(len(t)):
    f_el = elastic_force(s[i])
    f_fric = coulomb_friction(v[i], f_el)
    f_visc = -c * v[i]
    f_total = f_el + f_fric + f_visc

    f_el_array[i] = f_el
    a[i] = f_total / m

# =========================================================
# IMPRESSÃO DE RESULTADOS PRINCIPAIS
# =========================================================
a0_ideal = (k * x0) / m
vmax_num = np.max(v)
amax_num = np.max(a)
fmax_num=np.max(f_el_array)
f_magnetic=(fmax_num*0.224)
s_final = s[-1]

print("===== RESULTADOS =====")
print(f"Massa m                = {m:.3f} kg")
print(f"Constante k            = {k:.3f} N/m")
print(f"Alongamento inicial x0 = {x0:.3f} m")
print(f"Aceleração inicial ideal = {a0_ideal:.3f} m/s² ({a0_ideal/g:.3f} g)")
print(f"Velocidade máxima numérica = {vmax_num:.3f} m/s")
print(f"Aceleração máxima numérica = {amax_num:.3f} m/s² ({amax_num/g:.3f} g)")
print(f"Força numérica = {fmax_num:.3f} N ")
print(f"Força requerida pelo imã = {f_magnetic:.3f} lbf ")
print(f"Deslocamento final em t={t_final:.2f}s = {s_final:.3f} m")

# instante em que o elástico deixa de tracionar
idx_relax = np.where((x0 - s) <= 0)[0]
if len(idx_relax) > 0:
    t_relax = t[idx_relax[0]]
    print(f"Elástico relaxa completamente em t = {t_relax:.4f} s")
else:
    print("O elástico não relaxou completamente dentro do tempo simulado.")

# =========================================================
# PLOTS
# =========================================================
plt.rcParams["font.family"] = "Arial"
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11
})

# posição
plt.figure(figsize=(8, 5))
plt.plot(t, s, label="s(t)")
plt.axhline(x0, linestyle="--", label="s = x0 (elástico relaxado)")
plt.xlabel("Tempo [s]")
plt.ylabel("Posição [m]")
plt.title("Posição do carrinho")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# velocidade
plt.figure(figsize=(8, 5))
plt.plot(t, v, label="v(t)")
plt.xlabel("Tempo [s]")
plt.ylabel("Velocidade [m/s]")
plt.title("Velocidade do carrinho")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# aceleração
plt.figure(figsize=(8, 5))
plt.plot(t, a, label="a(t)")
plt.axhline(4 * g, linestyle="--", label="4 g")
plt.xlabel("Tempo [s]")
plt.ylabel("Aceleração [m/s²]")
plt.title("Aceleração do carrinho")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# força do elástico
plt.figure(figsize=(8, 5))
plt.plot(t, f_el_array, label="F_elástico(t)")
plt.xlabel("Tempo [s]")
plt.ylabel("Força [N]")
plt.title("Força do elástico")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()