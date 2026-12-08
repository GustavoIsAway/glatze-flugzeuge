#!/usr/bin/env python3
"""Sobrepoe a resposta analitica continua e a recursao discreta para
varios periodos de amostragem T (item 3c do enunciado)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from td1 import L_FIXO, recursao, degrau_analitico

# G1 como exemplo: trocar aqui para o teu grupo
NOME, R, C = "G1", 30.0, 2.2e-6
wn = 1.0 / np.sqrt(L_FIXO * C)
zeta = (R / 2.0) * np.sqrt(C / L_FIXO)
T_crit = R * C

print(f"{NOME}: R={R} ohm  L=1 mH  C={C*1e6} uF")
print(f"  zeta = {zeta:.4f}   wn = {wn:.0f} rad/s   1/wn = {1/wn*1e6:.1f} us")
print(f"  limite de estabilidade: T < RC = {T_crit*1e6:.1f} us\n")

t_fim = 0.8e-3
t = np.linspace(0, t_fim, 20000)
y_cont = degrau_analitico(t, zeta, wn)

casos = [
  (1e-6,  "T = 1 us  (T << 1/wn)",            "#1D9E75"),
  (20e-6, "T = 20 us (intermediario)",        "#EF9F27"),
  (60e-6, "T = 60 us (perto do limite)",      "#D85A30"),
  (70e-6, "T = 70 us (acima -> instavel)",    "#E24B4A"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for ax, limites in ((ax1, (0, 1.6)), (ax2, (-3, 4))):
  ax.plot(t * 1e3, y_cont, "k-", lw=2, label="analitica contínua y(t)", zorder=5)
  for T, rotulo, cor in casos:
    n = int(t_fim / T) + 1
    y, (a1, a0, b0) = recursao(R, L_FIXO, C, T, n)
    tk = np.arange(n) * T
    ax.plot(tk * 1e3, y, "o-", ms=2.5, lw=0.9, color=cor, alpha=0.85, label=rotulo)
  ax.axhline(1.0, color="#888780", lw=0.7, ls="--")
  ax.set_xlabel("t (ms)")
  ax.set_ylabel("y (V)")
  ax.set_xlim(0, t_fim * 1e3)
  ax.set_ylim(*limites)
  ax.grid(alpha=0.25, lw=0.5)

ax1.set_title(f"{NOME}: contínuo × discretizado (zoom)")
ax2.set_title(f"T crítico = RC = {T_crit*1e6:.0f} us — acima disso diverge")
ax2.legend(fontsize=8, loc="upper left")

fig.tight_layout()
fig.savefig("continuo_vs_discreto.png", dpi=150, bbox_inches="tight")
print("continuo_vs_discreto.png salvo")

# tabela de erro por T
print(f"\n{'T (us)':>8} {'a1':>9} {'a0':>9} {'|raizes|':>10} {'erro max':>10}")
for T in [1e-6, 5e-6, 20e-6, 40e-6, 60e-6, 66e-6, 70e-6]:
  n = int(t_fim / T) + 1
  y, (a1, a0, b0) = recursao(R, L_FIXO, C, T, n)
  raizes = np.roots([1, -a1, a0])
  tk = np.arange(n) * T
  ref = degrau_analitico(tk, zeta, wn)
  err = np.max(np.abs(y - ref)) if np.isfinite(y).all() else np.inf
  print(f"{T*1e6:8.1f} {a1:9.4f} {a0:9.4f} {np.max(np.abs(raizes)):10.5f} {err:10.4f}")
