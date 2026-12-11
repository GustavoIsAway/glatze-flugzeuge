import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
R,L,C=97,1e-3,100e-9
A,T=1.,1e-6
wn=1/np.sqrt(L*C); a=R/(2*L); w=np.sqrt(wn**2-a*a)
OUT=Path(__file__).resolve().parent

def g(t):
 q=np.maximum(t,0); return 1-np.exp(-a*q)*(np.cos(w*q)+a/w*np.sin(w*q))
def h(t):
 q=np.maximum(t,0); return wn**2/w*np.exp(-a*q)*np.sin(w*q)/1000

def root(f,l,r):
 for _ in range(70):
  m=(l+r)/2
  if f(l)*f(m)<=0:r=m
  else:l=m
 return (l+r)/2

def fmt(v,n=2):return f'{v:.{n}f}'.replace('.',',')
def save(fig,name):
 fig.tight_layout();fig.savefig(OUT/name,dpi=300,bbox_inches='tight');plt.close(fig)
def arrow(ax,x,y,tx,ty,label):
 ax.annotate(label,(x,y),xytext=(tx,ty),arrowprops=dict(arrowstyle='->',lw=.9),fontsize=10,bbox=dict(boxstyle='round,pad=.25',fc='white',alpha=.9,ec='none'))
t=np.linspace(-5e-6,150e-6,12001); u=t*1e6
p=np.pi/w; t10=root(lambda t:g(t)-.1,0,p);t90=root(lambda t:g(t)-.9,0,p);ts=root(lambda t:g(t)-.98,2*p,3*p)
fig,ax=plt.subplots(figsize=(12,6.5));ax.plot(u,(t>=0).astype(float),'--',label='Entrada: degrau de 1 V');ax.plot(u,g(t),lw=2,label='Saída no capacitor');ax.axhspan(.98,1.02,alpha=.14,label='Faixa de ±2%');ax.axhline(1,ls=':',lw=1)
for q,v in [(t10,.1),(t90,.9),(p,g(p)),(ts,.98)]:
 x=q*1e6;ax.plot(x,v,'o',ms=5);ax.vlines(x,0,v,linestyles=':',lw=1)
for v,q in [(.1,t10),(.9,t90)]:ax.hlines(v,0,q*1e6,linestyles=':',lw=1)
arrow(ax,t10*1e6,.1,9,.26,f't₁₀ = {fmt(t10*1e6)} µs');arrow(ax,t90*1e6,.9,3,1.12,f't₉₀ = {fmt(t90*1e6)} µs')
arrow(ax,p*1e6,g(p),47,1.29,f'Vmax = {fmt(g(p),3)} V\nMp = {fmt((g(p)-1)*100)}%\ntp = {fmt(p*1e6)} µs')
arrow(ax,ts*1e6,.98,89,.69,f'ts = {fmt(ts*1e6)} µs\nÚltima entrada na faixa de 2%')
ax.annotate('',(t90*1e6,-.09),(t10*1e6,-.09),arrowprops=dict(arrowstyle='<->'));ax.text((t90+t10)*.5e6,-.12,f'tr = {fmt((t90-t10)*1e6)} µs',ha='center',va='top',fontsize=10)
ax.text(148,1.035,'Regime permanente: 1 V',ha='right',fontsize=10);ax.set(xlim=(-5,150),ylim=(-.21,1.47),xlabel='Tempo após a aplicação do degrau (µs)',ylabel='Tensão (V)',title='RLC série — resposta ao degrau e parâmetros temporais');ax.grid(alpha=.2);ax.legend(loc='lower right');save(fig,'degrau_anotado.png')
q=np.arctan(w/a)/w; qn=q+p; q2=q+2*p; tau=1/a; env=wn**2/w/1000*np.exp(-a*np.maximum(t,0)); mask=t>=0
fig,ax=plt.subplots(figsize=(12,6.5));ax.plot(u,h(t),lw=2,label='Impulso ideal h(t)');ax.plot(u,(g(t)-g(t-T))/(T*1000),'--',lw=1.6,label='Pulso de 1 V e 1 µs (normalizado)');ax.plot(u[mask],env[mask],':',label='Envoltória positiva');ax.plot(u[mask],-env[mask],':',label='Envoltória negativa');ax.axhline(0,lw=.8)
for x in [q,qn,q2]:ax.plot(x*1e6,h(x),'o',ms=5);ax.vlines(x*1e6,0,h(x),linestyles=':',lw=.8)
arrow(ax,q*1e6,h(q),25,75,f'Pico positivo: {fmt(h(q))} × 10³ s⁻¹\nt = {fmt(q*1e6)} µs');arrow(ax,qn*1e6,h(qn),60,-44,f'Pico negativo: {fmt(h(qn))} × 10³ s⁻¹\nt = {fmt(qn*1e6)} µs')
ax.annotate('',(q2*1e6,28),(q*1e6,28),arrowprops=dict(arrowstyle='<->'));ax.text((q+q2)*.5e6,31,f'Td = {fmt(2*p*1e6)} µs | fd = {fmt(w/(2*np.pi*1000))} kHz',ha='center',fontsize=10)
ax.axvline(tau*1e6,ls=':',lw=1);arrow(ax,tau*1e6,wn**2/w/1000/np.e,58,54,f'τ = 1/α = {fmt(tau*1e6)} µs\nEnvoltória cai a 36,8%')
ax.set(xlim=(-5,150),ylim=(-125,125),xlabel='Tempo após a aplicação do impulso (µs)',ylabel='Resposta normalizada (10³ s⁻¹)',title='RLC série — resposta impulsiva e amortecimento');ax.grid(alpha=.2);ax.legend(loc='lower right');save(fig,'impulso_anotado.png')
