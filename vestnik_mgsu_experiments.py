# -*- coding: utf-8 -*-
"""
Reliability assessment of steel roof trusses using active-learning Kriging and correlated snow load analysis
"""
import time
import warnings
import numpy as np
import pandas as pd
import scipy.stats as st
from scipy.stats import qmc
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})

# ==============================================================================
# 1. ГЕОМЕТРИЯ, ТОПОЛОГИЯ И МКЭ-РЕШАТЕЛЬ ФЕРМЫ ПРАТТА
# ==============================================================================
def build_pratt_truss(L=36.0, H=3.6, n_panels=6):
    dx = L / n_panels
    bottom = [[i * dx, 0.0] for i in range(n_panels + 1)]
    top    = [[i * dx, H]   for i in range(n_panels + 1)]
    nodes  = np.array(bottom + top, dtype=float)

    bars, groups = [], []  # 0 - ВП, 1 - НП, 2 - решетка
    for i in range(n_panels):
        bars.append([i, i + 1]); groups.append(1)
    for i in range(n_panels):
        bars.append([7 + i, 7 + i + 1]); groups.append(0)
    for i in range(n_panels + 1):
        bars.append([i, 7 + i]); groups.append(2)
    for i in range(n_panels // 2):
        bars.append([7 + i, i + 1]); groups.append(2)
    for i in range(n_panels // 2, n_panels):
        bars.append([i, 7 + i + 1]); groups.append(2)

    return nodes, np.array(bars), np.array(groups)


NODES, BARS, GROUPS = build_pratt_truss()
VEC = NODES[BARS[:, 1]] - NODES[BARS[:, 0]]
LENGTHS = np.linalg.norm(VEC, axis=1)
CS = VEC / LENGTHS[:, None]
FREE_DOFS = np.setdiff1d(np.arange(28), [0, 1, 13])


def solve_truss_fem_single(x, B_step=6.0):
    """
    Расчет одной реализации вектора параметров x (9 переменных):
    x = [Sg(кПа), mu_s, W0(кПа), g_perm(кПа), Ry(МПа), E(МПа), A_top(см2), A_bot(см2), A_web(см2)]
    Возвращает минимальный запас несущей способности фермы g(x) в кН (отказ при g(x) <= 0).
    """
    Sg, mu_s, W0, g_perm, Ry, E, A_top, A_bot, A_web = x
    areas = np.array([A_top, A_bot, A_web])[GROUPS] * 1e-4  # см2 -> м2
    E_Pa = E * 1e6                                          # МПа -> Па

    K = np.zeros((28, 28))
    F = np.zeros(28)

    # Расчетное ветровое давление на высоте кровли z ~ 12..15 м: k(z)*gamma_f ~ 1.85
    w_eff_kPa = W0 * 1.85

    # 1) Горизонтальное действие ветра СЛЕВА НАПРАВО (+X), строго по расчетной схеме:
    # Наветренный напор слева (c_н = +0.8 в узлы 0 и 7) и подветренный отсос справа (c_п = -0.5 -> тянет в +X узлы 6 и 13)
    h_trib_wall = 5.4  # грузовая высота парапета и стенового ограждения верхнего яруса, м
    F_wind_unit = w_eff_kPa * 1e3 * B_step * h_trib_wall
    F[2 * 7  + 0] += 0.8 * F_wind_unit          # Активный напор вправо (+X) в верхний левый узел 7
    F[2 * 0  + 0] += 0.8 * 0.5 * F_wind_unit    # В нижний опорный узел 0
    F[2 * 13 + 0] += 0.5 * F_wind_unit          # Подветренный отсос вправо (+X) в верхний правый узел 13
    F[2 * 6  + 0] += 0.5 * 0.5 * F_wind_unit    # В правый опорный каток (узел 6 свободен по X!)

    # 2) Вертикальная нагрузка на верхний пояс (узлы 7..13): Постоянная + Снег с мешком - Ветровой отсос кровли вверх
    panel_len = 6.0
    for idx, node_id in enumerate(range(7, 14)):
        trib = 0.5 * panel_len if idx in (0, 6) else panel_len
        snow_factor = mu_s if idx > 3 else (0.5 * (1.0 + mu_s) if idx == 3 else 1.0)
        # Ветровой отсос вверх (разгружает покрытие): слева на отрыве потока сильнее (-0.60), справа в зоне мешка слабее (-0.20)
        ce_suction = -0.60 if idx < 3 else (-0.35 if idx == 3 else -0.20)
        q_vert_kPa = g_perm + Sg * snow_factor + (w_eff_kPa * ce_suction) * 0.6  # 0.6 - коэфф. сочетания второй временной нагрузки
        F[2 * node_id + 1] = -q_vert_kPa * 1e3 * B_step * trib

    # Сборка глобальной матрицы жесткости K (28x28)
    EA_L = E_Pa * areas / LENGTHS
    for e, (n1, n2) in enumerate(BARS):
        c, s = CS[e]
        k_loc = EA_L[e] * np.array([
            [ c*c,  c*s, -c*c, -c*s],
            [ c*s,  s*s, -c*s, -s*s],
            [-c*c, -c*s,  c*c,  c*s],
            [-c*s, -s*s,  c*s,  s*s]
        ])
        dofs = [2*n1, 2*n1+1, 2*n2, 2*n2+1]
        K[np.ix_(dofs, dofs)] += k_loc

    # Решение системы уравнений МКЭ
    u = np.zeros(28)
    u[FREE_DOFS] = np.linalg.solve(K[np.ix_(FREE_DOFS, FREE_DOFS)], F[FREE_DOFS])

    # Продольные усилия в 25 стержнях (кН): + растяжение, - сжатие
    du = u[np.column_stack([2*BARS[:,1], 2*BARS[:,1]+1])] - u[np.column_stack([2*BARS[:,0], 2*BARS[:,0]+1])]
    N_kN = EA_L * np.sum(du * CS, axis=1) / 1e3

    # Устойчивость сжатого верхнего пояса по СП 16.13330 (гибкость пояса lambda = 95 -> заметная роль модуля E!)
    lam_bar = 95.0 * np.sqrt(Ry / E)
    phi_b = np.clip(1.0 - (0.073 - 5.53 * Ry / E) * (lam_bar ** 1.5), 0.30, 1.0)

    N_ult_top = phi_b * (Ry * 1e3) * (A_top * 1e-4)    # Предельное усилие сжатия ВП, кН
    N_ult_bot = (Ry * 1e3) * (A_bot * 1e-4)            # Предельное усилие растяжения НП, кН
    N_ult_web = 0.90 * (Ry * 1e3) * (A_web * 1e-4)     # Предельное усилие опорных раскосов решетки, кН

    margin_top = N_ult_top - np.max(np.abs(N_kN[GROUPS == 0]))
    margin_bot = N_ult_bot - np.max(N_kN[GROUPS == 1])
    margin_web = N_ult_web - np.max(np.abs(N_kN[GROUPS == 2]))
    return float(min(margin_top, margin_bot, margin_web))

def evaluate_fem_batch(X_matrix):
    X_arr = np.atleast_2d(X_matrix)
    return np.array([solve_truss_fem_single(row) for row in X_arr])

# ==============================================================================
# 2. ВЕРОЯТНОСТНАЯ МОДЕЛЬ 9 ПАРАМЕТРОВ (ГСП ПО ГОСТ 30245, СТАЛЬ С345)
# ==============================================================================
def make_lognorm(mean, cv):
    sigma_ln = np.sqrt(np.log(1.0 + cv**2))
    mu_ln = np.log(mean) - 0.5 * sigma_ln**2
    return st.lognorm(s=sigma_ln, scale=np.exp(mu_ln))


def make_gumbel(mean, cv):
    std = mean * cv
    beta = std * np.sqrt(6.0) / np.pi
    loc = mean - 0.5772156649 * beta
    return st.gumbel_r(loc=loc, scale=beta)


PARAM_INFO = [
    ("Sg",     "Снеговая нагрузка Sg, кПа",     make_gumbel(1.45, 0.28),   1.45),
    ("mu_s",   "Коэфф. снегового мешка mu_s",   make_lognorm(1.10, 0.15),  1.10),
    ("W0",     "Ветровой напор W0, кПа",        make_gumbel(0.23, 0.30),   0.23),
    ("g_perm", "Постоянная нагрузка g, кПа",    st.norm(1.60, 1.60*0.07),  1.60),
    ("Ry",     "Предел текучести С345 Ry, МПа", make_lognorm(380.0, 0.07), 380.0),
    ("E",      "Модуль упругости E, МПа",       make_lognorm(2.06e5, 0.04),2.06e5),
    ("A_top",  "Площадь ВП A_top, см2",         st.norm(74.0, 74.0*0.04),  74.0),
    ("A_bot",  "Площадь НП A_bot, см2",         st.norm(43.5, 43.5*0.04),  43.5),
    ("A_web",  "Площадь решетки A_web, см2",    st.norm(34.5, 34.5*0.04),  34.5),
]

PARAM_NAMES = [p[0] for p in PARAM_INFO]
DISTS = [p[2] for p in PARAM_INFO]
MEANS = np.array([p[3] for p in PARAM_INFO], dtype=float)

# 7 активных переменных (после редукции размерности)
ACTIVE_IDX = [0, 1, 2, 3, 4, 5, 6]  # Sg, mu_s, W0, g_perm, Ry, E, A_top
ACTIVE_NAMES = [PARAM_NAMES[i] for i in ACTIVE_IDX]


def u_to_x(U):
    P = st.norm.cdf(np.atleast_2d(U))
    return np.column_stack([
        DISTS[j].ppf(np.clip(P[:, j], 1e-12, 1.0 - 1e-12))
        for j in range(len(DISTS))
    ])


def sample_mc_correlated(n_samples, R_corr=None, seed=42):
    """Генерация выборки через гауссову копулу (преобразование Натафа)."""
    rng = np.random.default_rng(seed)
    d = len(DISTS)
    Z = rng.standard_normal((n_samples, d))
    if R_corr is not None:
        L = np.linalg.cholesky(R_corr)
        U = Z @ L.T
    else:
        U = Z
    return u_to_x(U)


def expand_active_to_full(X_act):
    X_full = np.tile(MEANS, (X_act.shape[0], 1))
    X_full[:, ACTIVE_IDX] = X_act
    return X_full


def pf_to_beta(pf):
    if pf <= 0.0:
        return np.inf
    if pf >= 1.0:
        return -np.inf
    return float(-st.norm.ppf(pf))

# ==============================================================================
# 3. ЭКСПЕРИМЕНТ 2: ВЛИЯНИЕ КОРРЕЛЯЦИИ (ТОЛЬКО NumPy/SciPy, БЫСТРО И НАДЕЖНО)
# ==============================================================================
def run_experiment_correlation(N_corr=40_000, seed=2026):
    print("\n" + "=" * 78)
    print("ЭКСПЕРИМЕНТ 2: ВЛИЯНИЕ КОРРЕЛЯЦИИ ПАРАМЕТРОВ (ГАУССОВА КОПУЛА / НАТАФ)")
    print("=" * 78)
    scenarios = [
        ("Независимые (базовый)", 0.0, 0.0),
        ("rho(Sg, mu_s) = 0.3",   0.3, 0.0),
        ("rho(Sg, mu_s) = 0.5",   0.5, 0.0),
        ("rho(Sg, mu_s) = 0.7",   0.7, 0.0),
        ("rho(Ry, E) = 0.5",      0.0, 0.5),
        ("Обе: 0.5 и 0.5",        0.5, 0.5),
    ]
    rows = []
    pf_base = None
    for label, rho_snow, rho_steel in scenarios:
        R = np.eye(len(DISTS))
        R[0, 1] = R[1, 0] = rho_snow
        R[4, 5] = R[5, 4] = rho_steel
        t0 = time.perf_counter()
        X = sample_mc_correlated(N_corr, R_corr=R, seed=seed)
        g = evaluate_fem_batch(X)
        dt = time.perf_counter() - t0
        pf = float(np.mean(g <= 0.0))
        if pf_base is None:
            pf_base = pf
        beta = pf_to_beta(pf)
        cv_pf = float(np.sqrt((1.0 - pf) / (N_corr * max(pf, 1e-12)))) * 100.0
        ratio = pf / pf_base if pf_base > 0 else np.nan
        rows.append({
            "Сценарий": label,
            "rho_Sg_mus": rho_snow,
            "rho_Ry_E": rho_steel,
            "N_MC": N_corr,
            "N_fail": int(np.sum(g <= 0.0)),
            "Pf": pf,
            "beta": beta,
            "CoV_%": cv_pf,
            "Pf/Pf_base": ratio,
            "time_s": dt,
        })
        print(f"{label:24s} | Pf = {pf:.4e} | beta = {beta:.3f} | CoV = {cv_pf:5.1f}% | x{ratio:.2f} | {dt:.1f} с")

    df = pd.DataFrame(rows)
    df.to_csv("exp2_correlation.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    snow_df = df[df["rho_Ry_E"] == 0.0]
    ax.plot(snow_df["rho_Sg_mus"], snow_df["Pf"] * 1e3, marker="o", linewidth=2, color="#1d4ed8", label="rho(Ry, E) = 0.0")
    both_row = df[df["Сценарий"] == "Обе: 0.5 и 0.5"].iloc[0]
    ax.scatter([both_row["rho_Sg_mus"]], [both_row["Pf"] * 1e3], color="#dc2626", s=80, zorder=5,
               label="rho(Sg, mu_s)=0.5, rho(Ry, E)=0.5")
    ax.set_xlabel("Коэффициент корреляции $\\rho(S_g, \\mu_s)$")
    ax.set_ylabel("Вероятность отказа $P_f \\cdot 10^{3}$")
    ax.set_title("Влияние корреляции снеговых нагрузок на надёжность фермы Пратта")
    ax.legend()
    plt.tight_layout()
    plt.savefig("fig2_correlation_effect.png")
    plt.close(fig)
    print("Сохранены: exp2_correlation.csv, fig2_correlation_effect.png")
    return df

# ==============================================================================
# 4. ЭКСПЕРИМЕНТ 1: МНОГОКРАТНЫЕ ПРОГОНЫ СУРРОГАТОВ И AK-MCS (20 SEEDS)
# ==============================================================================
def run_experiment_multiseed(n_seeds=20, N_pool=40_000, N_static=40, N_init=18, max_added=65):
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPRegressor
    from sklearn.svm import SVR
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C

    print("\n" + "=" * 78)
    print(f"ЭКСПЕРИМЕНТ 1: СТАТИСТИЧЕСКАЯ ВОСПРОИЗВОДИМОСТЬ ({n_seeds} НЕЗАВИСИМЫХ ПРОГОНОВ)")
    print("=" * 78)

    X_pool_full = sample_mc_correlated(N_pool, seed=42)
    S_pool = X_pool_full[:, ACTIVE_IDX]
    g_true_pool = evaluate_fem_batch(expand_active_to_full(S_pool))
    Pf_ref = float(np.mean(g_true_pool <= 0.0))
    beta_ref = pf_to_beta(Pf_ref)
    print(f"Эталон (N_pool={N_pool}): Pf_ref = {Pf_ref:.4e}, beta_ref = {beta_ref:.3f}, отказов = {int(np.sum(g_true_pool <= 0.0))}")

    scaler_pool = StandardScaler().fit(S_pool)
    S_pool_sc = scaler_pool.transform(S_pool)

    records = []
    for seed in range(n_seeds):
        # Статичный LHS для MLP, SVR, Кригинг
        lhs = qmc.LatinHypercube(d=len(ACTIVE_IDX), optimization="random-cd", seed=100 + seed)
        P_stat = lhs.random(N_static)
        X_stat = np.column_stack([DISTS[ACTIVE_IDX[j]].ppf(P_stat[:, j]) for j in range(len(ACTIVE_IDX))])
        y_stat = evaluate_fem_batch(expand_active_to_full(X_stat))

        sc = StandardScaler().fit(X_stat)
        X_stat_sc = sc.transform(X_stat)
        S_stat_pool_sc = sc.transform(S_pool)

        static_models = {
            "MLP": MLPRegressor(hidden_layer_sizes=(24, 12), activation="tanh", alpha=1.0,
                                solver="lbfgs", max_iter=1500, random_state=seed),
            "SVR": SVR(kernel="rbf", C=250.0, epsilon=0.5),
            "Kriging_static": GaussianProcessRegressor(
                kernel=C(100.0, (1.0, 1e5)) * Matern(length_scale=np.ones(len(ACTIVE_IDX)),
                                                     length_scale_bounds=(1e-2, 1e3), nu=2.5),
                alpha=1e-6, normalize_y=True, n_restarts_optimizer=2, random_state=seed
            ),
        }

        for mname, mdl in static_models.items():
            t0 = time.perf_counter()
            mdl.fit(X_stat_sc, y_stat)
            g_pred = mdl.predict(S_stat_pool_sc)
            dt = time.perf_counter() - t0
            pf_hat = float(np.mean(g_pred <= 0.0))
            rel_err = abs(pf_hat - Pf_ref) / Pf_ref * 100.0
            records.append({
                "seed": seed, "model": mname, "n_fem_calls": N_static,
                "Pf": pf_hat, "beta": pf_to_beta(pf_hat), "rel_err_%": rel_err,
                "min_U": np.nan, "time_s": dt,
            })

        # AK-MCS
        t0 = time.perf_counter()
        lhs_ak = qmc.LatinHypercube(d=len(ACTIVE_IDX), optimization="random-cd", seed=500 + seed)
        P_init = lhs_ak.random(N_init)
        X_doe = np.column_stack([DISTS[ACTIVE_IDX[j]].ppf(P_init[:, j]) for j in range(len(ACTIVE_IDX))])
        y_doe = evaluate_fem_batch(expand_active_to_full(X_doe))
        used = set()
        min_U = 0.0
        pf_ak = np.nan

        for it in range(max_added + 1):
            krig = GaussianProcessRegressor(
                kernel=C(100.0, (1.0, 1e5)) * Matern(length_scale=np.ones(len(ACTIVE_IDX)),
                                                     length_scale_bounds=(1e-2, 1e3), nu=2.5),
                alpha=1e-6, normalize_y=True, n_restarts_optimizer=1, random_state=seed
            )
            krig.fit(scaler_pool.transform(X_doe), y_doe)
            g_hat, sig_hat = krig.predict(S_pool_sc, return_std=True)
            sig_hat = np.maximum(sig_hat, 1e-9)
            pf_ak = float(np.mean(g_hat <= 0.0))
            U = np.abs(g_hat) / sig_hat
            for u_idx in used:
                U[u_idx] = np.inf
            best_idx = int(np.argmin(U))
            min_U = float(U[best_idx])
            if min_U >= 2.0 or it == max_added:
                break
            used.add(best_idx)
            x_new = S_pool[best_idx:best_idx + 1]
            y_new = evaluate_fem_batch(expand_active_to_full(x_new))
            X_doe = np.vstack([X_doe, x_new])
            y_doe = np.concatenate([y_doe, y_new])

        dt = time.perf_counter() - t0
        records.append({
            "seed": seed, "model": "AK-MCS", "n_fem_calls": len(y_doe),
            "Pf": pf_ak, "beta": pf_to_beta(pf_ak),
            "rel_err_%": abs(pf_ak - Pf_ref) / Pf_ref * 100.0,
            "min_U": min_U, "time_s": dt,
        })
        print(f"Seed {seed+1:2d}/{n_seeds}: AK-MCS calls={len(y_doe):2d}, minU={min_U:.2f}, Pf={pf_ak:.3e}, err={abs(pf_ak-Pf_ref)/Pf_ref*100:5.1f}%")

    df = pd.DataFrame(records)
    df.to_csv("exp1_multiseed.csv", index=False)

    summary = df.groupby("model").agg(
        calls_med=("n_fem_calls", "median"),
        calls_q25=("n_fem_calls", lambda s: np.percentile(s, 25)),
        calls_q75=("n_fem_calls", lambda s: np.percentile(s, 75)),
        pf_med=("Pf", "median"),
        err_med=("rel_err_%", "median"),
        err_q25=("rel_err_%", lambda s: np.percentile(s, 25)),
        err_q75=("rel_err_%", lambda s: np.percentile(s, 75)),
        time_med=("time_s", "median"),
    )
    print("\nСВОДКА (МЕДИАНА [Q25; Q75]):")
    print(summary.to_string())

    order = ["MLP", "SVR", "Kriging_static", "AK-MCS"]
    data_plot = [df[df["model"] == m]["rel_err_%"].values for m in order]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.boxplot(data_plot, labels=["MLP\n(N=40)", "SVR\n(N=40)", "Кригинг\n(N=40)", "AK-MCS\n(адапт.)"],
               showmeans=True)
    ax.set_ylabel("Относительная ошибка оценки $P_f$, %")
    ax.set_title(f"Разброс точности метамоделей по {n_seeds} независимым прогонам")
    plt.tight_layout()
    plt.savefig("fig1_multiseed_boxplot.png")
    plt.close(fig)
    print("Сохранены: exp1_multiseed.csv, fig1_multiseed_boxplot.png")
    return df, summary

# ==============================================================================
# 5. ЗАПУСК
# ==============================================================================
# В Colab раскомментируйте строку ниже:
# !pip install -q scikit-learn

print(f"Проверка МКЭ в средних значениях: g(X_mean) = {solve_truss_fem_single(MEANS):.2f} кН")

# 1) Эксперимент 2: влияние корреляции (гауссова копула / преобразование Натафа)
df_corr = run_experiment_correlation(N_corr=40_000, seed=2026)

# 2) Эксперимент 1: статистическая воспроизводимость суррогатов (20 seeds)
df_ms, summary_ms = run_experiment_multiseed(
    n_seeds=20,
    N_pool=40_000,
    N_static=40,
    N_init=18,
    max_added=65,
)

# Красивый вывод таблиц в Google Colab / Jupyter
try:
    from IPython.display import display
    display(df_corr)
    display(summary_ms.round(4))
except Exception:
    pass

# Скачивание результатов на компьютер в Google Colab (при необходимости раскомментируйте):
# from google.colab import files
# for fname in ["exp1_multiseed.csv", "exp2_correlation.csv", "fig1_multiseed_boxplot.png", "fig2_correlation_effect.png"]:
#     files.download(fname)
