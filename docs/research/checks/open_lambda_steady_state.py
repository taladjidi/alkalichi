import numpy as np
# open 3-level: |1>,|2> ground, |3> excited; laser on 2-3 only; units Gamma=1
def rho_ss(Om,D,Gt,G1=3/8,G2=5/8,Gam=1.0):
    n=3; I=np.eye(n)
    H=np.zeros((n,n),complex); H[2,2]=-D; H[1,2]=H[2,1]=-Om/2
    def k(i,j): M=np.zeros((n,n)); M[i,j]=1; return M
    Ls=[np.sqrt(Gam/2)*k(0,2),np.sqrt(Gam/2)*k(1,2)]
    # superoperator, row-major vec
    S=-1j*(np.kron(H,I)-np.kron(I,H.T))
    for L in Ls:
        LdL=L.conj().T@L
        S+=np.kron(L,L.conj())-0.5*np.kron(LdL,I)-0.5*np.kron(I,LdL.T)
    S-=Gt*np.eye(n*n)            # everything leaves at Gt
    b=np.zeros(n*n,complex); b[0]=G1*Gt; b[4]=G2*Gt   # influx into rho11, rho22
    r=np.linalg.solve(S,-b).reshape(n,n); return r
Gt=1e-3; gam=0.5+Gt
for D in (0.0,-5.0):
    # chi ∝ rho32/Om ; find intensity (Om^2) where Im part halves relative to weak
    w=rho_ss(1e-6,D,Gt)[2,1]/1e-6
    a=Gam=1.0; aa=1/(2*gam); bb=Gt/gam
    Es2=2*bb*(1+aa)/(1+bb)*gam**2      # (hbar gamma/mu)^2 units -> Om^2 units
    for Om2 in (Es2*(1+(D/gam)**2),):
        v=rho_ss(np.sqrt(Om2),D,Gt)[2,1]/np.sqrt(Om2)
        print(f"D={D} ratio chi(I=Is_eff)/chi(0) = {v/w:.5f} (thesis formula predicts 0.5)")
    print("  Es^2/Es2lvl^2 =",Es2/(0.5), " vs 4Gt/Gamma =",4*Gt)
