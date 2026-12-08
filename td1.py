#!/usr/bin/env python3
"""TD1 - QXD0144: projeto e discretizacao de filtro RLC serie.

L fixo em 1 mH (dado do enunciado). Escolhe-se R e C comerciais.
Discretizacao por diferencas finitas para frente (Euler explicito).
"""

import numpy as np

L_FIXO = 1e-3

E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
       3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]

GRUPOS = [
  ("G1", 0.05, 0.5e-3, 0.12e-3),
  ("G2", 0.10, 1.0e-3, 0.25e-3),
  ("G3", 0.15, 0.8e-3, 0.18e-3),
  ("G4", 0.02, 1.5e-3, 0.40e-3),
  ("G5", 0.20, 0.4e-3, 0.08e-3),
]


def e24_faixa(dec_min, dec_max):
  out, d = [], dec_min
  while d <= dec_max * 1.0001:
    out += [m * d for m in E24]
    d *= 10
  return np.array(out)


def zeta_de_mp(mp):
  lm = np.log(mp)
  return -lm / np.sqrt(np.pi**2 + lm**2)


def wn_alvo(zeta, ts, tr):
  """wn que atende ts (+-2%) e tr (10-90%); vale o mais exigente."""
  w_ts = 4.0 / (zeta * ts)
  w_tr = (0.8 + 2.5 * zeta) / tr
  return max(w_ts, w_tr), w_ts, w_tr


# --- resposta analitica continua (sem caixa-preta)
def degrau_analitico(t, zeta, wn):
  if zeta < 1.0:
    wd = wn * np.sqrt(1 - zeta**2)
    return 1 - np.exp(-zeta * wn * t) * (np.cos(wd * t)
                                         + zeta / np.sqrt(1 - zeta**2) * np.sin(wd * t))
  a = wn * np.sqrt(zeta**2 - 1)
  return 1 - np.exp(-zeta * wn * t) * (np.cosh(a * t) + zeta * wn / a * np.sinh(a * t))


def impulso_analitico(t, zeta, wn):
  wd = wn * np.sqrt(1 - zeta**2)
  return wn / np.sqrt(1 - zeta**2) * np.exp(-zeta * wn * t) * np.sin(wd * t)


# --- recursao de Euler explicito, exatamente como no enunciado
def recursao(r, l, c, T, n, x=None):
  """y[k+2] = (2 - RT/L) y[k+1] - (1 - RT/L + T^2/LC) y[k] + (T^2/LC) x[k]"""
  a1 = 2.0 - r * T / l
  a0 = 1.0 - r * T / l + T**2 / (l * c)
  b0 = T**2 / (l * c)
  if x is None:
    x = np.ones(n)                 # degrau unitario
  y = np.zeros(n)
  y[0] = 0.0                       # condicoes iniciais do enunciado
  y[1] = 0.0
  for k in range(n - 2):
    y[k + 2] = a1 * y[k + 1] - a0 * y[k] + b0 * x[k]
  return y, (a1, a0, b0)


def medir(t, y):
  y_inf = y[-1]
  mp = max(0.0, (y.max() - y_inf) / y_inf)

  def cruz(nivel):
    alvo = nivel * y_inf
    i = int(np.argmax(y >= alvo))
    if i == 0:
      return t[0]
    return t[i-1] + (alvo - y[i-1]) * (t[i] - t[i-1]) / (y[i] - y[i-1])

  tr = cruz(0.90) - cruz(0.10)
  fora = np.abs(y - y_inf) > 0.02 * y_inf
  ts = t[np.max(np.nonzero(fora))] if fora.any() else 0.0
  return mp, ts, tr


def projetar(nome, mp_spec, ts_spec, tr_spec):
  zeta_a = zeta_de_mp(mp_spec)
  wn_a, w_ts, w_tr = wn_alvo(zeta_a, ts_spec, tr_spec)

  # com L fixo: C = 1/(wn^2 L),  R = 2 zeta wn L
  c_ideal = 1.0 / (wn_a**2 * L_FIXO)
  r_ideal = 2.0 * zeta_a * wn_a * L_FIXO

  # busca E24 em C e R mantendo zeta >= alvo e wn >= alvo
  lista_c = e24_faixa(1e-9, 1e-4)
  lista_r = e24_faixa(1e0, 1e4)
  melhor, erro = None, np.inf
  for c in lista_c[(lista_c > 0.3 * c_ideal) & (lista_c < 3 * c_ideal)]:
    wn = 1.0 / np.sqrt(L_FIXO * c)
    if wn < wn_a:
      continue
    for r in lista_r[(lista_r > 0.5 * r_ideal) & (lista_r < 3 * r_ideal)]:
      zeta = (r / 2.0) * np.sqrt(c / L_FIXO)
      if zeta < zeta_a:
        continue
      e = np.log(zeta / zeta_a)**2 + 0.25 * np.log(wn / wn_a)**2
      if e < erro:
        erro, melhor = e, (r, c, zeta, wn)

  r, c, zeta, wn = melhor
  t = np.linspace(0, 4 * ts_spec, 200000)
  y = degrau_analitico(t, zeta, wn)
  mp, ts, tr = medir(t, y)

  print(f"\n=== {nome} ===  (Mp<={mp_spec*100:.0f}%  ts<={ts_spec*1e3:.2f}ms  tr<{tr_spec*1e3:.3f}ms)")
  print(f"  alvo     zeta={zeta_a:.4f}  wn={wn_a:8.0f} rad/s   (manda o {'tr' if w_tr>w_ts else 'ts'})")
  print(f"  ideal    R={r_ideal:7.2f} ohm   C={c_ideal*1e6:7.3f} uF   (L fixo = 1 mH)")
  print(f"  E24      R={r:7.1f} ohm   C={c*1e6:7.3f} uF")
  print(f"  obtido   zeta={zeta:.4f}  wn={wn:8.0f} rad/s  ({wn/(2*np.pi):6.0f} Hz)")
  print(f"  medido   Mp={mp*100:5.2f}%   ts={ts*1e3:6.3f} ms   tr={tr*1e3:6.4f} ms")
  print(f"  R vs gerador (50 ohm): {'OK' if r > 55 else '*** R MENOR QUE O GERADOR ***'}")
  print(f"  limite de estabilidade T < R*C = {r*c*1e6:.3f} us")
  return dict(nome=nome, r=r, c=c, l=L_FIXO, zeta=zeta, wn=wn,
              mp=mp, ts=ts, tr=tr, ts_spec=ts_spec)


if __name__ == "__main__":
  res = [projetar(*g) for g in GRUPOS]
