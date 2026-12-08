#!/usr/bin/env python3
"""Discretizacao por Euler explicito + verificacao da condicao de estabilidade."""

import numpy as np
from td1 import (L_FIXO, GRUPOS, zeta_de_mp, wn_alvo, recursao,
                 degrau_analitico, medir)

print("=" * 72)
print("1) CONFLITO: R exigido vs. 50 ohm do gerador")
print("=" * 72)
print(f"{'grupo':6} {'zeta':>7} {'R se ts= (exato)':>17} {'R min p/ 50ohm':>15} {'ts resultante':>14}")
for nome, mp, ts_s, tr_s in GRUPOS:
  z = zeta_de_mp(mp)
  wa, _, _ = wn_alvo(z, ts_s, tr_s)
  r_exato = 2 * z * wa * L_FIXO
  # se R_total = 50 ohm (so o gerador, sem resistor externo):
  wn_50 = 50.0 / (2 * z * L_FIXO)
  ts_50 = 4.0 / (z * wn_50)
  tr_50 = (0.8 + 2.5 * z) / wn_50
  print(f"{nome:6} {z:7.4f} {r_exato:14.1f} ohm {50.0:12.0f} ohm "
        f"{ts_50*1e3:11.3f} ms  (tr={tr_50*1e3:.4f} ms, lim {tr_s*1e3:.3f})")

print("\n" + "=" * 72)
print("2) CONDICAO DE ESTABILIDADE DISCRETA (Euler explicito)")
print("=" * 72)
print("""
  z^2 - (2 - RT/L) z + (1 - RT/L + T^2/LC) = 0

  Jury para z^2 + a1 z + a0, com a1 = -(2 - RT/L), a0 = 1 - RT/L + T^2/LC:
    1 + a1 + a0 = T^2/LC          > 0   sempre
    1 - a1 + a0 = 4 - 4*z*wn*T + (wn*T)^2 > 0   sempre (disc. < 0 p/ zeta<1)
    |a0| < 1    ->  (wn*T)^2 < 2*zeta*wn*T  ->  T < 2*zeta/wn

  Como 2*zeta/wn = R*sqrt(C/L)*sqrt(LC) = R*C:

        T < R * C          <-- a constante de tempo RC e o limite
""")

# --- verificacao numerica do limite, grupo por grupo
R = {"G1": (30.0, 2.2e-6), "G2": (11.0, 12e-6), "G3": (13.0, 6.8e-6),
     "G4": (12.0, 18e-6), "G5": (24.0, 1.5e-6)}

print(f"{'grupo':6} {'T<RC previsto':>14} {'T critico medido':>17}  confere")
for nome, (r, c) in R.items():
  t_prev = r * c
  # busca binaria do T onde a recursao diverge
  lo, hi = t_prev * 0.5, t_prev * 2.0
  for _ in range(60):
    mid = 0.5 * (lo + hi)
    y, _ = recursao(r, L_FIXO, c, mid, 4000)
    if np.isfinite(y[-1]) and np.abs(y[-1]) < 10:
      lo = mid
    else:
      hi = mid
  print(f"{nome:6} {t_prev*1e6:11.2f} us {lo*1e6:14.2f} us   "
        f"{'sim' if abs(lo/t_prev - 1) < 0.02 else 'NAO'}")
