import numpy as np
# Rb87 D2, Steck 2.3.4: <J||er||J'> = 3.58424e-29 C m, Gamma = 2pi*6.0666 MHz, lambda = 780.241 nm
D=3.58424e-29; G=2*np.pi*6.0666e6; lam=780.241e-9; k=2*np.pi/lam
eps0=8.8541878128e-12; hbar=1.054571817e-34; kB=1.380649e-23
T=423.15; L=0.2; frac_F2=5/8
# Steck 2.3.4 eq. 1 (Alcock, liquid): log10 P(torr) = 2.881 + 4.312 - 4040/T.
# (An earlier version used the Nesmeyanov form of older Steck revisions, 19 % lower.)
P=10**(2.881+4.312-4040/T)*133.322; N=P/(kB*T)
beta=2*np.pi*1.03e-13  # D2 self-broadening, rad/s m^3 (Weller Table I, 1.03e-7 Hz cm^3)
pref=N*D**2/3/(eps0*hbar)
for Gs in (0, beta*N):
  for d in (2e9,3.5e9,5e9):
    Dl=2*np.pi*d; g=(G+Gs)/2
    chi=frac_F2*pref/(-Dl-1j*g)
    print(f"Gself/2pi={Gs/2/np.pi/1e6:4.1f} MHz  |D|={d/1e9} GHz  OD={k*abs(chi.imag)*L:5.2f}  linear phase={k*abs(chi.real)/2*L:6.0f} rad")
print(f"N={N:.3e} m^-3")
