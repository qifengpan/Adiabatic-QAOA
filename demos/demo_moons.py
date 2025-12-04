import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qaoa_circuit import *
from data_points import * 
from data_generator import *
from scheduler import *

import time
import numpy as np
#import cupy as cp  # GPU-backed NumPy alternative
from qiskit_aer import Aer,AerSimulator
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo

import matplotlib.pyplot as plt

from scipy.sparse import kron, identity, csc_matrix

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for _ in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size),disconnection_prob))
    return points_set
   
def evaluate_results_of_lr_qaoa(backend, scheduler, points_samples, n_qubits, n_layers):
    '''
    evaluate the probability and mean value of applying lr-qaoa to all point
    '''
    results = []
    for sample_i in points_samples:
        results.append(sample_i.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_qubits, n_layers, scheduler))
    return results

def plot_results_in_scatter_points(x,y,labels,axislabels,save_path=None):
    '''
    plot the given x and y as scatter points
    '''
    for i in range(len(x)):
        plt.scatter(x[i], y[i], label=labels[i], zorder=3)
    plt.xlabel(axislabels[0])
    plt.ylabel(axislabels[1])
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")  # Save figure with high resolution
        print(f"Figure saved to {save_path}")
    plt.show()

def construct_hamiltonian(Data_Point):
    """
    Construct the Hamiltonian H = sum(J_ij Z_i Z_j) + sum(h_i Z_i).
    """
    sol, f_best, mdl = solve_maxcut(Data_Point.qubo_matrix)
    ising_hamiltonian = FromDocplex2IsingModel(mdl).ising_model
    max_weight = max(ising_hamiltonian.weights) # Normalization
    normalized_hamiltonian = {tuple(i) : w / max_weight for i, w in zip(ising_hamiltonian.terms, ising_hamiltonian.weights) if abs(w) > 1e-9}
    H = get_matrix_operator_from_hamiltonian(normalized_hamiltonian,Data_Point.qubo_matrix.shape[0])
    return H
def get_matrix_operator_from_hamiltonian(hamiltonian, n_qubits):
    """Convert a Hamiltonian into a matrix representation using scipy with sparse matrix"""
    sigma_z = csc_matrix([[1, 0], [0, -1]], dtype=complex)
    I = identity(2, format='csc', dtype=complex)
    hamiltonian_as_matrix = csc_matrix((2**n_qubits, 2**n_qubits), dtype=complex)

    for qbits, value in hamiltonian.items():
        interaction_term = 1
        for i in range(n_qubits):
            if i in qbits:
                interaction_term = kron(interaction_term, sigma_z, format='csc')
            else:
                interaction_term = kron(interaction_term, I, format='csc')

        hamiltonian_as_matrix += value * interaction_term

    return hamiltonian_as_matrix

def calculate_energy_gap(matrix):
    """
    Calculate the gap for a given matrix.
    :param matrix: Input matrix (e.g., Hamiltonian matrix)
    :return: (smallest eigenvalue - second smallest eigenvalue)
    """
    eigenvalues = eigvalsh(matrix)
    smallest_absolute_einval = eigenvalues[0]
    second_smallest_absolute_einval = eigenvalues[2]
    print(smallest_absolute_einval)
    print(second_smallest_absolute_einval)
    return abs(smallest_absolute_einval - second_smallest_absolute_einval)


if __name__ == "__main__":

   
    backend = AerSimulator(device='CPU')
    scheduler_lin = QAOAScheduler(LinearScheduler(del_beta=0.4,del_gamma=0.4))
    scheduler_exp = QAOAScheduler(ExponentialScheduler(del_beta=0.4,del_gamma=0.4,k=1.2))

#    points_sets_samples_1 = datapoint_set_generator(moons_points, data_point_size=22, sample_size=10)
#    results_1 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_1, 22, 44)
#
#    points_sets_samples_2 = datapoint_set_generator(moons_points, data_point_size=18, sample_size=10)
#    results_2 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 18, 36)

    points_sets_samples_3 = datapoint_set_generator(moons_points, data_point_size=14, sample_size=10)
    results_3_lin = evaluate_results_of_lr_qaoa(backend, scheduler_lin, points_sets_samples_3, 14, 28)
    results_3_exp = evaluate_results_of_lr_qaoa(backend, scheduler_exp, points_sets_samples_3, 14, 28)
    x_feature = []
#    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_1])
#    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_2])
#    x_feature.append([i_points.calculate_hamiltonian_engery_gap() for i_points in points_sets_samples_3])


    H_list = [construct_hamiltonian(i_point) for i_point in points_sets_samples_3]
    print("hamiltonian construction done\n")
    H_spectral_gap = [calculate_energy_gap(i_matrix.toarray()) for i_matrix in H_list]
    x_feature.append(H_spectral_gap)
    x_feature.append(H_spectral_gap)

    y_feature = []
#3    y_feature.append([i_result["probability"] for i_result in results_1])
#3    y_feature.append([i_result["probability"] for i_result in results_2])
    y_feature.append([i_result["probability"] for i_result in results_3_lin])
    y_feature.append([i_result["probability"] for i_result in results_3_exp])
    print(np.mean(y_feature[0])) 
    print(np.mean(y_feature[1]))
    
    labels = ['lin','exp']
    axislabels = ['modified gap', 'propability of finding the ground state']
    #save_path = "./moons_data_set_with_linear_scheduler"
    save_path = None
    plot_results_in_scatter_points(x_feature, y_feature,labels,axislabels,save_path=save_path)

