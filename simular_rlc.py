import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

R, L, C = 97, 1e-3, 100e-9
A, T = 1., 1e-6
wn = 1/np.sqrt(L*C)
alpha = R/(2*L)
wd = np.sqrt(wn**2-alpha**2)
fn = wn/(2*np.pi)
OUT = Path(__file__).resolve().parent

def step(t):
    q = np.maximum(t, 0)
    return 1-np.exp(-alpha*q)*(np.cos(wd*q)+alpha/wd*np.sin(wd*q))

def impulse(t):
    q = np.maximum(t, 0)
    return wn**2/wd*np.exp(-alpha*q)*np.sin(wd*q)

def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=300, bbox_inches='tight')
    plt.close(fig)

def decorate(ax, xlabel='Tempo (µs)', ylabel='Tensão (V)'):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.25)
    ax.legend(loc='best')

t = np.linspace(-10e-6, 150e-6, 8001)
fig, ax = plt.subplots(figsize=(9,4.5))
ax.plot(t*1e6, A*(t>=0), '--', label='Entrada: degrau de 1 V')
ax.plot(t*1e6, A*step(t), label='Saída no capacitor')
ax.axhspan(.98,1.02,alpha=.12,label='Faixa de ±2%')
ax.set_title('RLC série — resposta ao degrau')
decorate(ax)
finish(fig,'degrau.png')

fig, ax = plt.subplots(figsize=(9,4.5))
y = A*(step(t)-step(t-T))
ax.plot(t*1e6, impulse(t)/1e3, '--', label='Impulso ideal h(t)')
ax.plot(t*1e6, y/(A*T)/1e3, label='Pulso de 1 V e 1 µs (normalizado)')
ax.set_title('RLC série — resposta impulsiva')
decorate(ax,ylabel='Resposta normalizada (10³ s⁻¹)')
finish(fig,'impulso.png')

# Superposição exata de respostas ao degrau em cada borda.
fig, axes = plt.subplots(3,1,figsize=(10,9))
for ax, f, label in zip(axes,[1000,fn,50000],['Abaixo de fₙ','Igual a fₙ','Acima de fₙ']):
    period=1/f
    t=np.linspace(0,4*period,16001)
    x=A*((t % period)<period/2)
    y=np.zeros_like(t)
    for k in range(9):
        y+=A*(-1)**k*step(t-k*period/2)
    ax.plot(t*1e6,x,'--',label='Entrada quadrada')
    ax.plot(t*1e6,y,label='Saída no capacitor')
    ax.set_title(f'{label} — {f/1000:.3f} kHz')
    ax.set_ylim(-.25,1.25)
    decorate(ax)
fig.suptitle('RLC série — resposta a ondas quadradas (0–1 V, 50%)',fontsize=15)
finish(fig,'ondas_quadradas.png')
