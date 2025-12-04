import numpy as np
from qiskit.quantum_info import SparsePauliOp, Pauli


def construct_ising_hamiltonian_as_matrix(hamiltonian, n_qubits):
    """
    Constructs a Hamiltonian matrix using Qiskit instead of QuTiP.

    Parameters:
        hamiltonian (dict): Dictionary where keys are tuples of qubit indices and values are coefficients.
        n_qubits (int): Number of qubits.

    Returns:
        np.ndarray: The Hamiltonian matrix in computational basis.
    """
    # Initialize the Hamiltonian operator as an identity matrix
    full_hamiltonian = SparsePauliOp(["I" * n_qubits], coeffs=[0.0])

    # Process Hamiltonian terms
    for qbits, value in hamiltonian.items():
        if len(qbits) == 1:  # Single-qubit Z interaction
            pauli_string = ["I"] * n_qubits
            pauli_string[qbits[0]] = "Z"
            full_hamiltonian += value * SparsePauliOp("".join(pauli_string))

        elif len(qbits) == 2:  # Two-qubit ZZ interaction
            pauli_string = ["I"] * n_qubits
            pauli_string[qbits[0]] = "Z"
            pauli_string[qbits[1]] = "Z"
            full_hamiltonian += value * SparsePauliOp("".join(pauli_string))

   # Convert to dense matrix representation
    return full_hamiltonian.to_matrix()

def construct_mixer_hamiltonian_as_matrix(n_qubits):
    # Initialize the Hamiltonian operator as an identity matrix
    full_hamiltonian = SparsePauliOp(["I" * n_qubits], coeffs=[0.0])

    for qubit in range(n_qubits):
        pauli_string = ["I"] * n_qubits
        pauli_string[qubit] = "X"
        full_hamiltonian += SparsePauliOp("".join(pauli_string))

    return full_hamiltonian.to_matrix()

def construct_counter_adiabatic_term(hamiltonian, n_qubits):
    """
    Constructs a Hamiltonian matrix using Qiskit instead of QuTiP.

    Parameters:
        hamiltonian (dict): Dictionary where keys are tuples of qubit indices and values are coefficients.
        n_qubits (int): Number of qubits.

    Returns:
        np.ndarray: The Hamiltonian matrix in computational basis.
    """
    # Initialize the Hamiltonian operator as an identity matrix
    full_hamiltonian = SparsePauliOp(["I" * n_qubits], coeffs=[0.0])

    # Process Hamiltonian terms
    for qbits, value in hamiltonian.items():
        if len(qbits) == 1:  # Single-qubit Y interaction
            pauli_string = ["I"] * n_qubits
            pauli_string[qbits[0]] = "Y"
            full_hamiltonian += value * SparsePauliOp("".join(pauli_string))

        elif len(qbits) == 2:  # Two-qubit YZ+ZY interaction
            YZ_string= ["I"] * n_qubits
            ZY_string= ["I"] * n_qubits

            YZ_string[qbits[0]] = "Y"
            YZ_string[qbits[1]] = "Z"

            ZY_string[qbits[0]] = "Z"
            ZY_string[qbits[1]] = "Y"

            full_hamiltonian += value * SparsePauliOp("".join(YZ_string))
            full_hamiltonian += value * SparsePauliOp("".join(ZY_string))

    # Convert to dense matrix representation
    return full_hamiltonian.to_matrix()
#def signal_function()
