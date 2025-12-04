from gauge_potential import calc_counter_adiabatic_coefficient_term
from util import log_execution_time 
import numpy as np
import cupy as cp  # GPU-backed NumPy alternative
from qiskit_aer import Aer,AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit

from docplex.mp.model import Model
from qiskit_optimization.translators import from_docplex_mp
from qiskit_optimization.algorithms import CplexOptimizer, GurobiOptimizer, GoemansWilliamsonOptimizer

from qiskit_optimization import QuadraticProgram

import pennylane as qml

import qristal.core

import copy

def contruct_maxcut_model(Qubo):
    """
    construct maxcut problem with given Qubo matrix using docplex model
    """
    # MIS model as a QUBO problem
    mdl = Model('MaxCut')
    num_vertices = Qubo.shape[0]
    x = {i: mdl.binary_var(name=f"x_{i}") for i in range(num_vertices)}
    cost = 0
    for i in range(num_vertices):
        for j in range(num_vertices):
            cost += Qubo[i,j]* (x[i] *x[j])
    mdl.minimize(cost)
    #mdl.maximize(cost)
    return mdl

def qaoa_circ_qiskit(backend, hamiltonian, scheduler, n_layers, n_qubits, shots, agp_operator=None):
    """
    Assembling adiabatic QAOA layers with given adiabatic gauge potential operator
    """
    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))
    for ii in range(n_layers+1): # make sure t varies from 0 to 1
        t = ii/n_layers
        beta_t,gamma_t = scheduler.compute_beta_gamma(t)
        for qbits, value in hamiltonian.items():
            if len(qbits) == 1:
                qc.rz(2*gamma_t*float(value), qbits[0])
        for qbits, value in hamiltonian.items():
            if len(qbits) == 2:
                qc.rzz(2*gamma_t*float(value), *qbits)
        # be caraful about the sign of mixer term.
        # implementation according to paper:https://arxiv.org/pdf/2405.09169
        qc.rx(-2*beta_t, range(n_qubits))
        if(agp_operator):
            #qc.compose(agp_operator(qc,hamiltonian,scheduler,n_qubits,t),inplace=True)
            agp_operator(qc,hamiltonian,scheduler,n_qubits,t)

    qc = qc.reverse_bits()

    qc.measure_all()
    #depth = transpile(qc,backend, basis_gates=['u3', 'cx','rx','ry','rz'],optimization_level = 3).depth()
    depth = transpile(qc,backend, optimization_level=3).depth()
    probs = backend.run(qc, shots=int(shots)).result().get_counts()
    return probs, depth

def qaoa_circ_nv_center(backend, hamiltonian, scheduler, n_layers, n_qubits, shots, agp_operator=None):
    """
    Assembling adiabatic QAOA layers with given adiabatic gauge potential operator
    """
    qc = qristal.core.Circuit()
    for i_qubit in range(n_qubits):
        qc.h(i_qubit)
    for ii in range(n_layers+1): # make sure t varies from 0 to 1
        t = ii/n_layers
        beta_t,gamma_t = scheduler.compute_beta_gamma(t)
        for qbits, value in hamiltonian.items():
            if len(qbits) == 1:
                qc.rz(qbits[0], 2*gamma_t*float(value))
        for qbits, value in hamiltonian.items():
            if len(qbits) == 2:
                # implementing RZZ gate from RZ and CN gates
                qc.cnot(qbits[0],qbits[1])
                qc.rz(qbits[1], 2*gamma_t*float(value))
                qc.cnot(qbits[0],qbits[1])
        # be caraful about the sign of mixer term.
        # implementation according to paper:https://arxiv.org/pdf/2405.09169
        for i_qubit in range(n_qubits):
            qc.rx(i_qubit, -2*beta_t)
        if(agp_operator):
            #qc.compose(agp_operator(qc,hamiltonian,scheduler,n_qubits,t),inplace=True)
            agp_operator(qc,hamiltonian,scheduler,n_qubits,t)

    qc.measure_all()
    backend.irtarget = qc
    backend.calc_all_bitstring_counts=True
    backend.run()
    depth = 1
    probs = backend.results
    def convert2dict(qristal_results):
        results_dict={}
        for key in qristal_results:
            count = qristal_results[key]
            results_dict[str(key)[::-1]] = count # do a string reserve to fit with the solution's order
        return results_dict

    res = convert2dict(backend.results)
    return res, depth


def qaoa_circ_with_tracking(hamiltonian, scheduler, n_layers, n_qubits, agp_operator=None):
    """
    Assembling adiabatic QAOA layers with tracking of intermediate statevectors.
    """
    backend = Aer.get_backend('aer_simulator_statevector')

    qc_list = [QuantumCircuit(n_qubits)]*(n_layers+1)
    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))

    statevectors = {}  # Dictionary to store statevector after each step

    for ii in range(n_layers+1):  # Ensure t varies from 0 to 1
        t = ii/n_layers
        beta_t, gamma_t = scheduler.compute_beta_gamma(t)

        for qbits, value in hamiltonian.items():
            if len(qbits) == 1:
                qc.rz(2*gamma_t*float(value), qbits[0])

        for qbits, value in hamiltonian.items():
            if len(qbits) == 2:
                qc.rzz(2*gamma_t*float(value), *qbits)

        # Mixer term (X rotations)
        qc.rx(-2*beta_t, range(n_qubits))

        if agp_operator:
            agp_operator(qc, hamiltonian, scheduler, n_qubits, t)

        # Get statevector after this step
        qc_list[ii]= copy.deepcopy(qc)
        qc_list[ii].measure_all()
        qc_transpiled = transpile(qc_list[ii], backend)
        statevector = backend.run(qc_transpiled).result().get_counts()
        statevectors[f"Layer {ii}"] = statevector  # Store statevector for analysis

    qc = qc.reverse_bits()  # Reverse bits for final measurement
    qc.measure_all()

    return statevectors, qc  # Return tracked statevectors and final circuit

def qaoa_circ_pennylane(backend, hamiltonian, scheduler, n_layers, n_qubits, shots, agp_operator=None):
    """
    Assembling adiabatic QAOA layers with given adiabatic gauge potential operator in PennyLane
    """
    # Define a QNode on the provided device
    device = qml.device("lightning.gpu", wires=n_qubits, shots=shots)
    @qml.qnode(device)
    def circuit():
        # Initialize in |+> state (Hadamard on all qubits)
        for i in range(n_qubits):
            qml.Hadamard(wires=i)

        for ii in range(n_layers + 1):  # Ensure t varies from 0 to 1
            t = ii / n_layers
            beta_t, gamma_t = scheduler.compute_beta_gamma(t)

            # Apply phase separators (problem Hamiltonian evolution)
            for qbits, value in hamiltonian.items():
                if len(qbits) == 1:
                    qml.RZ(2 * gamma_t * float(value), wires=qbits[0])
                elif len(qbits) == 2:
                    qml.IsingZZ(2 * gamma_t * float(value), wires=qbits)

            # Apply mixer Hamiltonian (X-rotations)
            for i in range(n_qubits):
                qml.RX(-2 * beta_t, wires=i)

            # Apply adiabatic gauge potential if provided
            if agp_operator:
                agp_operator(qml, hamiltonian, scheduler, n_qubits, t)

        return qml.counts(wires=range(n_qubits))  # Equivalent to Qiskit’s get_counts()

    # Run the circuit
    counts = circuit()
    
    # Estimate the circuit depth in PennyLane
    depth = 1

    return counts, depth



def objective_maxcut(samples_dict, Qubo, optimal_solution):
    """
    analyzing results of QC with classical solution
    inputs:
        samples_dict: samples got by running quantum circuit
        Qubo: qubo matrix
        optimal_solution: solution given by classical solver
    """
    optimal_solution=np.array([int(char)*1.0 for char in optimal_solution[::-1]])
    optimal_cost = cost_maxcut(optimal_solution, Qubo)
    num_vertices = Qubo.shape[0]
    results = []
    probability = 0
    for bitstring, counts in samples_dict.items():
        #in samples_dict there are no bitstrings but integer values
        #bitstring=int_to_binary(bitstring, num_vertices)
        ### To Do: Check the order of the bitstrings --> Seems ok.
        bitstring=np.array([int(char)*1.0 for char in bitstring])
        cost = cost_maxcut(bitstring, Qubo)
        r  = cost / optimal_cost
        if np.abs(cost - optimal_cost) < 1e-8: # If the approximation ratio is 1 means the bitstring is the optimal solution
            probability += counts
        if optimal_cost - cost > 1e-8:
            print(f"There is a better cost than that of CPLEX by {optimal_cost - cost}!")
        results.append([cost, r, counts])
    results = np.array(results)
    shots = np.sum(results[:,2])
    mean_r = np.sum(results[:,0] * results[:,2])/(shots * optimal_cost)
    probability /= shots
    return {"results":np.array(results), "optimal_cost":optimal_cost, "r":mean_r, "probability":probability}


def cost_maxcut(bitstring, Qubo):
    """
    calculate cost with given solution and qubo matrix
    inputs:
        bitsring: array of binary integer
        Qubo: qubo matrix
    """
    cost = 0
    num_vertices = Qubo.shape[0]

    for i in range(num_vertices):
        for j in range(num_vertices):
            cost += Qubo[i,j]* (bitstring[i] *bitstring[j])
    return cost

def evaluate_minimum_of_given_matrix(M: np.array):
    mdl = Model('docplex model')
    x = mdl.binary_var_list(M.size)
    objective=objective_func(M, x)

    mdl.minimize(objective)
    mod=from_docplex_mp(mdl)
    _, offset = mod.to_ising()
    cplex = CplexOptimizer()
    result = cplex.solve(mod)
    f_best=result.fval
    return f_best

def solve_maxcut(matrix):
    """
    construct a maxcut problem using and solve the problem with classcial solver
    """
    mdl = contruct_maxcut_model(matrix)
    mdl.solve()  # Solve the problem using CPLEX
    # Extract the solution as a binary string
    sol = "".join(str(round(mdl.solution.get_value(f"x_{i}"))) for i in range(matrix.shape[0]))
    # Reverse the solution to match any required order
    sol = sol[::-1]
    # Return the solution and objective value
    return sol, mdl.objective_value, mdl

