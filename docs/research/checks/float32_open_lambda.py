import numpy as np
def lv(Om,D,Gt,G1=3/8,G2=5/8):
    n=3; I=np.eye(n); H=np.zeros((n,n),complex); H[2,2]=-D; H[1,2]=H[2,1]=-Om/2
    def k(i,j): M=np.zeros((n,n)); M[i,j]=1; return M
    S=-1j*(np.kron(H,I)-np.kron(I,H.T))
    for L in (np.sqrt(.5)*k(0,2),np.sqrt(.5)*k(1,2)):
        LdL=L.conj().T@L; S+=np.kron(L,L.conj())-.5*np.kron(LdL,I)-.5*np.kron(I,LdL.T)
    S-=Gt*np.eye(9); b=np.zeros(9,complex); b[0]=G1*Gt; b[4]=G2*Gt; return S,-b
for Gt in (1e-2,1e-3,1e-4,1e-5):
  worst=0; cmax=0
  for Om in (1e-3,1e-1,1,10,100):
    for D in (0,-5,-100):
      S,b=lv(Om,D,Gt); r64=np.linalg.solve(S,b)[7]; r32=np.linalg.solve(S.astype(np.complex64),b.astype(np.complex64))[7]
      worst=max(worst,abs(r32-r64)/abs(r64)); cmax=max(cmax,np.linalg.cond(S))
  print(f"Gt/Gamma={Gt:g}: max rel err rho32 (c64 vs c128) = {worst:.1e}, max cond = {cmax:.1e}")
