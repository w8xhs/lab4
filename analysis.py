import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from statsmodels.tsa.stattools import acf
import warnings
warnings.filterwarnings('ignore')

years = list(range(2004, 2024))

debt = np.array([
    1_100_000, 1_213_000, 1_180_000, 1_160_000, 1_250_000,
    1_360_000, 1_440_000, 1_560_000, 1_680_000, 1_810_000,
    1_950_000, 2_020_000, 2_090_000, 2_200_000, 2_380_000,
    2_500_000, 2_650_000, 2_820_000, 3_050_000, 3_200_000,
], dtype=float)

#Описательная статистика
print("=== Описательная статистика ===")
print(f"Среднее:  {np.mean(debt):,.0f} млн долл.")
print(f"Медиана:  {np.median(debt):,.0f} млн долл.")
print(f"Std:      {np.std(debt, ddof=1):,.0f} млн долл.")
print(f"Мин:      {np.min(debt):,.0f} млн долл.")
print(f"Макс:     {np.max(debt):,.0f} млн долл.")

#Автокорреляции
n = len(debt)
acf_vals = acf(debt, nlags=10, fft=False)
conf = 1.96 / np.sqrt(n)
print(f"\n=== Автокорреляции (граница значимости ±{conf:.4f}) ===")
for i, v in enumerate(acf_vals):
    print(f"r({i:2d}) = {v:+.4f}")

#Линейный тренд
t = np.arange(n)
slope, intercept, r, p, se = stats.linregress(t, debt)
y_hat = intercept + slope * t
residuals = debt - y_hat
sigma = np.std(residuals)
print(f"\n=== Линейный тренд ===")
print(f"ŷ = {intercept:,.0f} + {slope:,.0f} · t")
print(f"R² = {r**2:.4f},  p = {p:.2e},  SE = {se:,.0f}")

#Скользящие средние
ma3 = pd.Series(debt).rolling(3, center=True).mean().values
ma5 = pd.Series(debt).rolling(5, center=True).mean().values

#Критерий Ирвина
print(f"\n=== Критерий Ирвина (λкр = 2.0) ===")
s = np.std(debt, ddof=1)
for i in range(1, n):
    lam = abs(debt[i] - debt[i-1]) / s
    flag = " - АНОМАЛИЯ" if lam > 2.0 else ""
    print(f"{years[i]}: λ = {lam:.3f}{flag}")

#Остатки
print(f"\n=== Остаточная компонента (σ = {sigma:,.0f}) ===")
for y, r in zip(years, residuals):
    flag = " ← > 2σ" if abs(r) > 2*sigma else ""
    print(f"{y}: {r:+,.0f}{flag}")

# ГРАФИКИ
# 1. Исходный ряд
plt.figure(figsize=(10, 5))
plt.plot(years, debt/1e6, marker='o', color='steelblue', linewidth=2, markersize=5)
plt.title('PPG Debt Stock, Low & Middle Income, 2004–2023')
plt.xlabel('Год')
plt.ylabel('Объём долга, трлн долл. США')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 2. Коррелограмма
plt.figure(figsize=(9, 4))
plt.bar(range(len(acf_vals)), acf_vals, color='steelblue', alpha=0.7)
plt.axhline(conf, color='red', linestyle='--', label=f'±{conf:.3f}')
plt.axhline(-conf, color='red', linestyle='--')
plt.axhline(0, color='black', linewidth=0.8)
plt.title('Коррелограмма (автокорреляции r(k))')
plt.xlabel('Лаг')
plt.ylabel('r(k)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 3. Скользящие средние
plt.figure(figsize=(10, 5))
plt.plot(years, debt/1e6, marker='o', color='steelblue', linewidth=1.5, markersize=4, label='Исходный ряд')
plt.plot(years, ma3/1e6, color='orange', linewidth=2, label='СС 3-летняя')
plt.plot(years, ma5/1e6, color='green', linewidth=2, label='СС 5-летняя')
plt.title('Сглаживание методом скользящей средней')
plt.xlabel('Год')
plt.ylabel('Объём долга, трлн долл. США')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 4. Линейный тренд
plt.figure(figsize=(10, 5))
plt.plot(years, debt/1e6, marker='o', color='steelblue', linewidth=1.5, markersize=5, label='Исходный ряд')
plt.plot(years, y_hat/1e6, color='red', linewidth=2, linestyle='--', label=f'Линейный тренд (R²={r**2:.3f})')
plt.title('Линейный тренд PPG Debt Stock, 2004–2023')
plt.xlabel('Год')
plt.ylabel('Объём долга, трлн долл. США')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 5. Остатки
plt.figure(figsize=(10, 4))
plt.bar(years, residuals/1e6, color=['red' if r < 0 else 'steelblue' for r in residuals], alpha=0.7)
plt.axhline(0, color='black', linewidth=1)
plt.axhline(2*sigma/1e6, color='orange', linestyle='--', label=f'+2σ')
plt.axhline(-2*sigma/1e6, color='orange', linestyle='--', label=f'-2σ')
plt.title('Остаточная компонента')
plt.xlabel('Год')
plt.ylabel('Остаток, трлн долл. США')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()