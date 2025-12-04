from qiskit import QuantumCircuit, generate_preset_pass_manager
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.quantum_info import Operator
import numpy as np


def are_circuits_identical(qc1: QuantumCircuit, qc2: QuantumCircuit, atol=1e-10) -> bool:
    """
    Check if the matrix representations of two quantum circuits are identical.

    Parameters:
        qc1 (QuantumCircuit): First quantum circuit.
        qc2 (QuantumCircuit): Second quantum circuit.
        atol (float): Absolute tolerance for numerical differences.

    Returns:
        bool: True if matrices are identical within tolerance, False otherwise.
    """
    # Get unitary matrices of the circuits
    unitary1 = Operator(qc1).data
    unitary2 = Operator(qc2).data

    # Compare the matrices element-wise
    return np.allclose(unitary1, unitary2, atol=atol)

if __name__=="__main__":
    qc = QuantumCircuit(2)
    op = SparsePauliOp(["ZY","YZ"], coeffs=[1,1])
    evo = PauliEvolutionGate(op,1) 
    qc.append(evo, qargs=[0,1])
    #qc.decompose()

    qc1 = QuantumCircuit(2)
    qc1.rx(np.pi/2,0)
    qc1.rzz(2,*[0,1])
    qc1.rx(-(np.pi)/2,0)
    qc1.rx(np.pi/2,1)
    qc1.rzz(2,*[0,1])
    qc1.rx(-(np.pi)/2,1)
    if are_circuits_identical(qc.decompose(),qc1):
        print('given circuits are indentical')
