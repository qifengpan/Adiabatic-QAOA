import numpy as np

import numpy as np
from qiskit import QuantumCircuit
import qiskit.quantum_info as qi

def add_yz_zy_interaction(qc, qubits, theta):
    """
    Implements the term e^{-iθ(Y_i Z_j - Z_i Y_j)} using Aer-supported gates.

    Args:
        qc (QuantumCircuit): Quantum circuit to modify.
        qubits (tuple): Qubit indices (i, j).
        theta (float): Interaction strength (θ = J_ij * fixed_parameter).
    """
    i, j = qubits

    # Term 1: e^{-iθ Y_i Z_j}
    qc.rx(-np.pi/2, i)        # Rotate Y_i → Z_i
    qc.rzz(-4 * theta, i, j)   # Apply Z_i Z_j interaction
    qc.rx(np.pi/2, i)         # Revert rotation

    # Term 2: e^{iθ Z_i Y_j}
    qc.rx(-np.pi/2, 1)        # Rotate Y_j → Z_j

    return qc
def exp_y0Z1(theta, qc):
    """Implements exp(-i theta/2 * Y0⊗Z1) on qc."""
    # Basis change on qubit 0: Y -> Z
    qc.rx(-np.pi/2, 0)
    # ZZ rotation: exp(-i theta/2 * Z0⊗Z1)
    qc.cx(0, 1)
    qc.rz(theta, 1)
    qc.cx(0, 1)
    # Undo basis change
    qc.rx(np.pi/2, 0)
    return qc

def exp_y1Z0(theta, qc):
    """Implements exp(-i theta/2 * Y1⊗Z0) on qc."""
    # Basis change on qubit 1: Y -> Z
    qc.rx(-np.pi/2, 1)
    # ZZ rotation: exp(-i theta/2 * Z1⊗Z0)  (same as Z0⊗Z1)
    qc.cx(1, 0)
    qc.rz(theta, 0)
    qc.cx(1, 0)
    # Undo basis change
    qc.rx(np.pi/2, 1)
    return qc

def exp_yz_yz(theta):
    """Constructs the full circuit for exp(-i theta/2 (Y0⊗Z1 + Y1⊗Z0))."""
    qc = QuantumCircuit(2)
    # Apply term 1 and then term 2 (order is interchangeable because they commute)
    exp_y0Z1(theta, qc)
    exp_y1Z0(theta, qc)
    return qc

if __name__ == "__main__":
    theta = 0.5  # Interaction strength (θ = J_ij * fixed_parameter)
    #qc = QuantumCircuit(2)
    #add_yz_zy_interaction(qc, (0, 1), theta)
    qc = exp_yz_yz(theta)
    op = qi.Operator(qc)
    #qc.draw("mpl")
    print(op.data)
