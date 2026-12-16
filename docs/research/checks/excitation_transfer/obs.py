"""Observables of the two-atom S matrix (coupled basis): class-summed probabilities."""
import numpy as np


def classes(sys_):
    lab = sys_["lab"]
    s1 = [i for i, (la, lb) in enumerate(lab) if la[0] == "e"]
    s2 = [i for i, (la, lb) in enumerate(lab) if la[0] == "g"]
    # in: (F'_A, F_B) ; transfer out: (F_A, F''_B) ; elastic out: (F'_A, F_B)
    cin = sorted(set((lab[i][0][1], lab[i][1][1]) for i in s1))
    ctr = sorted(set((lab[i][0][1], lab[i][1][1]) for i in s2))
    Min = np.zeros((len(cin), 256)); Mtr = np.zeros((len(ctr), 256)); Mel = np.zeros((len(cin), 256))
    for i in s1:
        Min[cin.index((lab[i][0][1], lab[i][1][1])), i] = 1
        Mel[cin.index((lab[i][0][1], lab[i][1][1])), i] = 1
    for i in s2:
        Mtr[ctr.index((lab[i][0][1], lab[i][1][1])), i] = 1
    return dict(cin=cin, ctr=ctr, Min=Min, Mtr=Mtr, Mel=Mel, s1=np.array(s1), s2=np.array(s2))


def class_probs(S, C):
    """T[n, cin, ctr] and E[n, cin, cel]: summed |S_ji|^2 over the classes, divided by 128 (isotropic average)."""
    P = np.abs(S) ** 2
    T = C["Mtr"] @ P @ C["Min"].T
    T = np.swapaxes(T, 1, 2) / 128
    E = np.swapaxes(C["Mel"] @ P @ C["Min"].T, 1, 2) / 128
    coh = np.einsum("nii->n", S[:, C["s1"][:, None], C["s1"][None, :]]) / 128
    return T, E, coh


def _tensors(J):
    from hfcore import RI
    return RI["tensors"](J)


def multipole_setup(sys_):
    """Input density matrices (coupled 256 basis) and output projectors, resint conventions, nucleus traced.

    Inputs: eA source: T^k_q(J_A) x 1_IA/4 (excited A) x 1_gB/8 ; gB source: 1_eA/16 x T^k_q(S_B) x 1_IB/4.
    """
    from hfcore import R
    TJ, TS = _tensors(R(3, 2)), _tensors(R(1, 2))
    Ug, Ue = sys_["Ug"], sys_["Ue"]
    U1 = np.kron(Ue, Ug)  # sector 1 coupled <- uncoupled (eA: mJ,mI ; gB: mS,mI)
    U2 = np.kron(Ug, Ue)
    I4 = np.eye(4) / 4
    ins = {}
    for (k, q), T in TJ.items():
        r = np.kron(np.kron(T, I4), np.eye(8) / 8)
        ins[("eA", k, q)] = U1 @ r @ U1.T
    for (k, q), T in TS.items():
        r = np.kron(np.eye(16) / 16, np.kron(T, I4))
        ins[("gB", k, q)] = U1 @ r @ U1.T
    return dict(ins=ins, TJ=TJ, TS=TS, U1=U1, U2=U2)


def multipole_channels(S, M):
    """Per trajectory: gains/survivals of electron multipoles, resint keys (src, dst, k) (k-averaged over q)."""
    n = S.shape[0]
    TJ, TS, U1, U2 = M["TJ"], M["TS"], M["U1"], M["U2"]
    S11 = S[:, :128, :128]; S21 = S[:, 128:, :128]
    out = {}
    for (src, k, q), rin in M["ins"].items():
        r1 = U1.T @ (S11 @ rin @ np.swapaxes(S11.conj(), 1, 2)) @ U1  # uncoupled eA(16) x gB(8)
        r2 = U2.T @ (S21 @ rin @ np.swapaxes(S21.conj(), 1, 2)) @ U2  # uncoupled gA(8) x eB(16)
        r1 = r1.reshape(n, 4, 4, 8, 4, 4, 8); r2 = r2.reshape(n, 2, 4, 16, 2, 4, 16)
        eA = np.einsum("najbkjb->nak", r1)
        r1b = r1.reshape(n, 16, 2, 4, 16, 2, 4)
        gB = np.einsum("nxaixbi->nab", r1b)
        gA = np.einsum("najbkjb->nak", r2)
        r2b = r2.reshape(n, 8, 4, 4, 8, 4, 4)
        eB = np.einsum("nxaixbi->nab", r2b)
        for dst, rho, Td in (("eA", eA, TJ), ("gB", gB, TS), ("gA", gA, TS), ("eB", eB, TJ)):
            if (k, q) in Td:
                key = (src, dst, k)
                out[key] = out.get(key, 0) + np.einsum("ij,nij->n", Td[(k, q)].conj(), rho) / (2 * k + 1)
    return out
