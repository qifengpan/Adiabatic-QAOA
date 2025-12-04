import numpy as np
from itertools import combinations
from qiskit.quantum_info import SparsePauliOp,Pauli
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit import QuantumCircuit
from scheduler import *
from util import log_execution_time
#import numba
from itertools import combinations

#@numba.jit(nopython=True, parallel=True)
def compute_sums(h_dict_values, j_pairs_values):
    """Compute sums needed for the CD coefficient formula."""
    sum_h_sq = np.sum(h_dict_values ** 2)
    sum_J_sq = np.sum(j_pairs_values ** 2)
    sum_h_4 = np.sum(h_dict_values ** 4)
    sum_J_4 = np.sum(j_pairs_values ** 4)
    
    return sum_h_sq, sum_J_sq, sum_h_4, sum_J_4

#@numba.jit(nopython=True, parallel=True)
def compute_h_sq_J_sq(h_dict, j_pairs):
    """Compute sum_{i≠j} h_i^2 J_ij^2."""
    sum_h_sq_J_sq = 0.0
    for (i, j), Jij in j_pairs.items():
        h_i_sq = h_dict.get(i, 0.0)**2
        sum_h_sq_J_sq += Jij**2 * h_i_sq

    return sum_h_sq_J_sq

#@numba.jit(nopython=True, parallel=True)
def compute_triple_J(j_pairs):
    """Compute sum_{i<j<k} (J_ij²J_ik² + J_ij²J_jk² + J_ik²J_jk²)."""
    sum_triple_J = 0.0
    all_qubits = set()
    for (i, j) in j_pairs:
        all_qubits.add(i)
        all_qubits.add(j)
    all_qubits = sorted(all_qubits)

    for triplet in combinations(all_qubits, 3):
        i, j, k = triplet
        if (i, j) in j_pairs and (i, k) in j_pairs and (j, k) in j_pairs:
            J_ij = j_pairs[(i, j)]
            J_ik = j_pairs[(i, k)]
            J_jk = j_pairs[(j, k)]
            term1 = (J_ij**2) * (J_ik**2)
            term2 = (J_ij**2) * (J_jk**2)
            term3 = (J_ik**2) * (J_jk**2)
            sum_triple_J += term1 + term2 + term3

    return sum_triple_J

def calc_counter_adiabatic_coefficient_term(hamiltonian, scheduler, t):
    """
    Calculate the counterdiabatic coefficient term α1 based on the given Hamiltonian and scheduler.
    analytical formaula of CD coefficient please refer Appendix A in paper
    https://arxiv.org/pdf/2405.01447
    
    Parameters:
        hamiltonian (dict): Dictionary where keys are tuples representing qubits,
                            and values are interaction strengths.
        scheduler: Scheduler object with a compute_beta_gamma() method.
        t (int): Time step.
    """
    # Extract h_i and J_ij terms from the Hamiltonian
    h_dict = {}
    j_pairs = {}
    
    for qubits,value in hamiltonian.items():
        if len(qubits) == 1:
            i = qubits[0]
            h_dict[i] = value
        elif len(qubits) == 2:
            i, j = sorted(qubits)
            if (i, j) not in j_pairs:
                j_pairs[(i, j)] = value
    
    # Compute sums for the formula components
    sum_h_sq = sum(hi**2 for hi in h_dict.values())
    sum_J_sq = sum(Jij**2 for Jij in j_pairs.values())
    sum_h_4 = sum(hi**4 for hi in h_dict.values())
    sum_J_4 = sum(Jij**4 for Jij in j_pairs.values())
    
    # Compute sum_{i≠j} h_i^2 J_ij^2
    sum_h_sq_J_sq = compute_h_sq_J_sq(h_dict, j_pairs) 
    
    # Compute sum_{i<j<k} (J_ij²J_ik² + J_ij²J_jk² + J_ik²J_jk²)
    sum_triple_J = compute_triple_J(j_pairs)
    
    # Retrieve lambda value from the scheduler, gamma is lambda in the formula
    _,lambda_val = scheduler.compute_beta_gamma(t)
    
    # Compute numerator and denominator for α₁
    numerator = (sum_h_sq + sum_J_sq) 
    denominator_term1 = (sum_h_sq + 4 * sum_J_sq) * (1 - lambda_val)**2
    denominator_term2 = lambda_val**2 * (sum_h_4 + sum_J_4 + 6 * sum_h_sq_J_sq + 6 * sum_triple_J)
    denominator = denominator_term1 + denominator_term2
    
    # Avoid division by zero
    if denominator == 0:
        return 0.0
    
    alpha = -0.25 * numerator / denominator
    return alpha

def YZ_gate(qc,qubits,value):
    qc.rx(np.pi/2,qubits[0])
    qc.rzz(2*value,*qubits)
    qc.rx(-(np.pi)/2,qubits[0])

def YZ_gate_pennylane(qml,qubits,value):
    qml.RX(np.pi/2, wires=qubits[0])
    qml.MultiRZ(2*value, wires=qubits)
    qml.RX(-(np.pi)/2, wires=qubits[0])


def ZY_gate(qc,qubits,value):
    qc.rx(np.pi/2,qubits[1])
    qc.rzz(2*value,*qubits)
    qc.rx(-(np.pi)/2,qubits[1])

def ZY_gate_pennylane(qml,qubits,value):
    qml.RX(np.pi/2,wires=qubits[1])
    qml.MultiRZ(2*value,wires=qubits)
    qml.RX(-(np.pi)/2,wires=qubits[1])



def counter_adiabatic_term_of_qubo(qc, hamiltonian, scheduler, n_qubits, t):
    """
    Calculate the counterdiabatic term in time step t based on the given Hamiltonian and scheduler.
    analytical formaula of CD coefficient please refer equation 5 and 7 in paper
    but be caraful about the gate tranformation! they use different basis!
    https://arxiv.org/pdf/2405.01447

    Parameters:
        hamiltonian (dict): Dictionary where keys are tuples representing qubits,
                            and values are interaction strengths.
        qc: circuit
        scheduler: Scheduler object with a compute_beta_gamma() method.
        t (int): Time step.
    """
    #qc_local = QuantumCircuit(n_qubits)
    # define the die_out_coeficient for counter adiabtic term
    # it is need only when the scheduler can't fulfill the requirement: df/dt(0)=df/dt(0)=0
    if isinstance(scheduler, PolynomialScheduler) or isinstance(scheduler, SigmoidScheduler):
        die_out_coefficient = 1
    else:
        adiabatic_term_scheduler=QAOAScheduler(PolynomialScheduler(del_beta=2/3.0, del_gamma=2/3.0))
        die_out_coefficient = adiabatic_term_scheduler.compute_time_derivative(t)/3
        #adiabatic_term_scheduler=QAOAScheduler(PiecewiseLinearScheduler())
        #die_out_coefficient = adiabatic_term_scheduler.compute_gamma(t)/3

    alpha_t =calc_counter_adiabatic_coefficient_term(hamiltonian,scheduler,t)
    lambda_t_derivertive = scheduler.compute_time_derivative(t)# lambda_t_derivertive in the formula equals derivative of gamma
    fixed_parameter = -2*lambda_t_derivertive*alpha_t*die_out_coefficient
    for qubits,value in hamiltonian.items():
        if len(qubits) == 1:
            qc.ry(2*fixed_parameter*float(value), qubits[0])
    for qubits, value in hamiltonian.items():
        if len(qubits) == 2:
            #local_hamil = SparsePauliOp(["YZ","ZY"], coeffs=[fixed_parameter* float(value)]*2)
            #evolution_gate = PauliEvolutionGate(local_hamil, time=1.0) # exp(-iHt), let t = 1
            #qc_local.append(evolution_gate, [qubits[0],qubits[1]])
            YZ_gate(qc,qubits,fixed_parameter* float(value))
            ZY_gate(qc,qubits,fixed_parameter* float(value))
    #return qc_local.decompose()
    return

def counter_adiabatic_term_of_qubo_pennylane(qml, hamiltonian, scheduler, n_qubits, t):
    """
    Calculate the counterdiabatic term in time step t based on the given Hamiltonian and scheduler.
    analytical formaula of CD coefficient please refer equation 5 and 7 in paper
    but be caraful about the gate tranformation! they use different basis!
    https://arxiv.org/pdf/2405.01447

    Parameters:
        hamiltonian (dict): Dictionary where keys are tuples representing qubits,
                            and values are interaction strengths.
        qc: circuit
        scheduler: Scheduler object with a compute_beta_gamma() method.
        t (int): Time step.
    """
    if isinstance(scheduler, PolynomialScheduler) or isinstance(scheduler, SigmoidScheduler):
        die_out_coefficient = 1
    else:
        adiabatic_term_scheduler=QAOAScheduler(PolynomialScheduler(del_beta=2/3.0, del_gamma=2/3.0))
        die_out_coefficient = adiabatic_term_scheduler.compute_time_derivative(t)/3
        #adiabatic_term_scheduler=QAOAScheduler(PiecewiseLinearScheduler())
        #die_out_coefficient = adiabatic_term_scheduler.compute_gamma(t)/3

    alpha_t =calc_counter_adiabatic_coefficient_term(hamiltonian,scheduler,t)
    lambda_t_derivertive = scheduler.compute_time_derivative(t)# lambda_t_derivertive in the formula equals derivative of gamma
    fixed_parameter = -2*lambda_t_derivertive*alpha_t*die_out_coefficient
    for qubits,value in hamiltonian.items():
        if len(qubits) == 1:
            qml.RY(2*fixed_parameter*float(value), wires=qubits[0])
    for qubits, value in hamiltonian.items():
        if len(qubits) == 2:
            #local_hamil = SparsePauliOp(["YZ","ZY"], coeffs=[fixed_parameter* float(value)]*2)
            #evolution_gate = PauliEvolutionGate(local_hamil, time=1.0) # exp(-iHt), let t = 1
            #qc_local.append(evolution_gate, [qubits[0],qubits[1]])
            YZ_gate_pennylane(qml,qubits,fixed_parameter* float(value))
            ZY_gate_pennylane(qml,qubits,fixed_parameter* float(value))
    #return qc_local.decompose()
    return

