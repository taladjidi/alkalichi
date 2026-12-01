import time, warnings, numpy as np, rydiqule as rq
warnings.filterwarnings("ignore")
import sys
nI, nD, dop = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]=="1"
g = rq.A_QState(5, 0, 0.5, f='all', m_f='all')
e = rq.A_QState(5, 1, 0.5, f='all', m_f='all')
c = rq.Cell('Rb87', [g, e], gamma_transit=0.1, cell_length=0.01)
kmag = 2*np.pi/795e-9*1e-6*1e-3  # placeholder; rydiqule kvec units checked below
c.add_coupling((g, e), rabi_frequency=np.linspace(0.1, 100, nI), detuning=np.linspace(-2*np.pi*3000, 2*np.pi*3000, nD), q=0, kunit=(1,0,0), label='probe')
print("basis", c.basis_size, "stack", c._stack_shape())
t=time.perf_counter(); sol = rq.solve_steady_state(c, doppler=dop); dt=time.perf_counter()-t
print(f"nI={nI} nD={nD} doppler={dop} time={dt:.2f}s per point={dt/(nI*nD)*1e3:.2f} ms")
chi = sol.get_susceptibility(); print(np.shape(chi))
