import sys
import numpy as np
from scipy.integrate import solve_ivp
from sympy.physics.quantum.cg import CG
from sympy import Rational as R

def cg(j1,m1,j2,m2,J,M):
    return float(CG(j1,m1,j2,m2,J,M).doit())

def mvals(J):
    return [J - i for i in range(int(2*J)+1)]

def atom_ops(J0, J1):
    g, e = mvals(J0), mvals(J1)
    nG, nE = len(g), len(e)
    n = nG + nE
    E = {}
    for q in (-1,0,1):
        M = np.zeros((n,n), complex)
        for i,m in enumerate(e):
            for j,mu in enumerate(g):
                M[nG+i, j] = cg(J0,mu,1,q,J1,m)
        E[q] = M
    X = (E[-1]-E[1])/np.sqrt(2); Y = 1j*(E[-1]+E[1])/np.sqrt(2); Z = E[0]
    d = [A + A.conj().T for A in (X,Y,Z)]
    return d, nG, nE

def tensors(J):
    ms = mvals(J); n=len(ms); out={}
    for k in range(int(2*J)+1):
        for q in range(-k,k+1):
            T=np.zeros((n,n),complex)
            for i,m in enumerate(ms):
                for j,mp in enumerate(ms):
                    if abs(m-mp-q)<1e-9:
                        T[i,j]=(-1)**(J-mp)*cg(J,m,J,-mp,k,q)
            out[(k,q)]=T
    return out

def setup(J0,J1):
    d,nG,nE = atom_ops(J0,J1); n=nG+nE
    idx=[]
    for i in range(nE):
        for j in range(nG): idx.append((nG+i, j))
    for j in range(nG):
        for i in range(nE): idx.append((j, nG+i))
    P = np.zeros((n*n, len(idx)))
    for c,(a,b) in enumerate(idx): P[a*n+b, c]=1
    dd = [[P.T @ np.kron(d[i], d[j]) @ P for j in range(3)] for i in range(3)]
    return dd, nG, nE

def W(dd, nvec):
    out = sum(dd[i][i] for i in range(3)).astype(complex)
    for i in range(3):
        for j in range(3):
            out = out - 3*nvec[i]*nvec[j]*dd[i][j]
    return out

def smatrix(dd, alpha):
    D = dd[0][0].shape[0]
    def rhs(th, y):
        U = y.reshape(D,D)
        nv = (np.sin(th), np.cos(th), 0.0)
        return (-1j*alpha*np.cos(th)*(W(dd,nv)@U)).ravel()
    sol = solve_ivp(rhs, (-np.pi/2, np.pi/2), np.eye(D,dtype=complex).ravel(),
                    rtol=1e-10, atol=1e-12, method='DOP853')
    return sol.y[:,-1].reshape(D,D)

def channels(S, nG, nE, TG, TE):
    na = nE*nG
    Saa, Sba = S[:na,:na], S[na:,:na]
    res = {}
    def evolve(rin):
        ra = Saa @ rin @ Saa.conj().T
        rb = Sba @ rin @ Sba.conj().T
        ra4 = ra.reshape(nE,nG,nE,nG); rb4 = rb.reshape(nG,nE,nG,nE)
        return dict(eA=np.einsum('ijkj->ik',ra4), gB=np.einsum('ijil->jl',ra4),
                    gA=np.einsum('ijkj->ik',rb4), eB=np.einsum('ijil->jl',rb4))
    srcs = (('eA',TE,np.eye(nG)/nG), ('gB',TG,np.eye(nE)/nE))
    for src, Tsrc, other in srcs:
        ks = sorted(set(k for k,_ in Tsrc))
        for k in ks:
            acc = {}
            for q in range(-k,k+1):
                if src=='eA':
                    rin = np.kron(Tsrc[(k,q)], other)
                else:
                    rin = np.kron(other, Tsrc[(k,q)])
                out = evolve(rin)
                for dst, Td in (('eA',TE),('gB',TG),('gA',TG),('eB',TE)):
                    if (k,q) in Td:
                        acc[dst] = acc.get(dst,0) + np.trace(Td[(k,q)].conj().T @ out[dst])/(2*k+1)
            for dst,v in acc.items():
                res[(src,dst,k)] = v
    res['coh'] = np.trace(Saa)/(nE*nG)
    return res

def parse(s):
    if '/' in s:
        a, b = s.split('/')
        return R(int(a), int(b))
    return int(s)

def main():
    J0 = parse(sys.argv[1]); J1 = parse(sys.argv[2])
    amax = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
    npts = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    dd, nG, nE = setup(J0, J1)
    TG, TE = tensors(J0), tensors(J1)
    alphas = np.concatenate([np.geomspace(1e-3, 1, 60, endpoint=False), np.linspace(1, amax, npts)])
    rows = []
    for a in alphas:
        S = smatrix(dd, a)
        err = np.abs(S.conj().T @ S - np.eye(S.shape[0])).max()
        assert err < 1e-6, err
        rows.append(channels(S, nG, nE, TG, TE))
    def integ(f):
        y = np.array([f(r) for r in rows]).real
        body = np.trapezoid(y / alphas**2, alphas) + y[0] / alphas[0]
        ntail = max(npts // 4, 20)
        tail = np.mean(y[-ntail:]) / alphas[-1]
        return body + tail, tail
    unit = 0.75 * np.pi
    print(f"J0={J0} J1={J1} amax={amax} npts={npts}; rates in units N*gamma*lbar^3")
    tot, tail = integ(lambda r: 1 - r['coh'])
    print(f"coh_HWHM {unit*tot:.4f}  FWHM {2*unit*tot:.4f}  (tail {unit*tail:.4f})")
    for key in [k for k in rows[0] if k != 'coh']:
        same = key[0] == key[1]
        if same:
            tot, tail = integ(lambda r, key=key: 1 - r[key])
        else:
            tot, tail = integ(lambda r, key=key: r[key])
        print(key, f"{'destr' if same else 'gain '} {unit*tot:.4f}  (tail {unit*tail:.4f})")

main()
