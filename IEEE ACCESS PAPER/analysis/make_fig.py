import math, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"font.family":"serif"})
th=lambda M,N: math.asin(math.sqrt(M/N))
P=lambda k,M,N: math.sin((2*k+1)*th(M,N))**2
rnd=lambda x:int(math.floor(x+.5))
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7))
N=64; Ms=list(range(1,N//4+1))
ks=[max(1,rnd(math.pi/4*math.sqrt(N/M))) for M in Ms]
ko=[max(0,rnd(math.pi/(4*th(M,N))-.5)) for M in Ms]
ax[0].plot(Ms,[P(k,M,N) for k,M in zip(ko,Ms)],"k-o",ms=3,label=r"exact $k_{\mathrm{opt}}$")
ax[0].plot(Ms,[P(k,M,N) for k,M in zip(ks,Ms)],"--s",color="0.45",ms=3,label=r"first-version rule")
ax[0].set_xlabel("marked count $M$  ($N=64$)"); ax[0].set_ylabel("ideal success $P_k$"); ax[0].legend(frameon=False,fontsize=8); ax[0].set_ylim(0,1.05); ax[0].set_xticks([1,4,8,12,16])
Ns=[8,16,32,64,128,256]; sh=[]
for n in Ns:
    s=[]
    for M in range(1,n//4+1):
        a=max(1,rnd(math.pi/4*math.sqrt(n/M))); b=max(0,rnd(math.pi/(4*th(M,n))-.5)); s.append(P(b,M,n)-P(a,M,n))
    sh.append(np.mean(s))
ax[1].bar([str(n) for n in Ns],sh,color="0.35"); ax[1].set_xlabel("database size $N$"); ax[1].set_ylabel("mean success shortfall\n(first-version rule)")
for a in ax: a.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig_exact_vs_asym.png",dpi=300)
