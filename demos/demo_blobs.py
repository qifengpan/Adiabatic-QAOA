import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qaoa_circuit import *
from data_points import * 
from data_generator import *
from scheduler import *
from gauge_potential import *

import time
import numpy as np
#import cupy as cp  # GPU-backed NumPy alternative
from qiskit_aer import Aer,AerSimulator
from qiskit.providers.basic_provider import BasicSimulator
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo

import matplotlib.pyplot as plt

from scipy.sparse import kron, identity, csc_matrix

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0, seeds=None):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for i in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size,seed=seeds[i]),disconnection_prob))
    return points_set
    
def random_generataor_with_fixed_clustering_distance(n_points,seed=None):
    '''generating a sample of random generator two clusters points '''
    rng = np.random.default_rng(seed)
    scale = (rng.random(),rng.random())#define packness of each cluster using a random number
    return random_two_clusters_points(cluster_distance_scale=2,scale=scale, n_points=n_points,seed=seed)
    
def evaluate_results_of_lr_qaoa(backend, scheduler, points_samples, n_qubits, n_layers,qaoa_circ_generator=None,agp_operator=None):
    '''
    evaluate the probability and mean value of applying lr-qaoa to all point
    '''
    results = []
    for sample_i in points_samples:
        results.append(sample_i.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_qubits, n_layers, scheduler, qaoa_circ_generator=qaoa_circ_generator, agp_operator=agp_operator))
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
    Calculate the gap for a given Halmiltonian.
    :param matrix: Input matrix (e.g., Hamiltonian matrix)
    :return: (smallest eigenvalue - second smallest eigenvalue)
    """
    eigenvalues = eigvalsh(matrix)
    smallest_absolute_einval = eigenvalues[0]
    second_smallest_absolute_einval = eigenvalues[2] # [0] and [1] are indentical
    print(smallest_absolute_einval)
    print(second_smallest_absolute_einval)
    return abs(smallest_absolute_einval - second_smallest_absolute_einval)


if __name__ == "__main__":

    file_name = './seeds_blobs_pointsize_18.txt'
    backend_qiskit = AerSimulator(device='CPU')
    #backend = BasicSimulator()
    # choose the scheduler type: linear or exponential
    scheduler_lin = QAOAScheduler(LinearScheduler())
    scheduler_exp_1_5 = QAOAScheduler(ExponentialScheduler(k=1.5))
    scheduler_exp_2 = QAOAScheduler(ExponentialScheduler(k=2))


    #backend1 = qristal.core.session()
    #backend1.sn=1024
    #backend1.qn=20
    #backend1.acc="qpp"
    #points_sets_samples_1 = datapoint_set_generator(blobs_points, data_point_size=20, sample_size=50)
    #results_1 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_1, 20, 400)

    #backend2 = qristal.core.session()
    #backend2.sn=1024
    #backend2.qn=18
    #backend2.acc="qpp"
    #points_sets_samples_2 = datapoint_set_generator(blobs_points, data_point_size=18, sample_size=50)
    #results_2 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 18, 324)
    
    #backend3 = qristal.core.session()
    #backend3.sn=1024
    #backend3.qn=10
    #backend3.acc="aer"
    #backend3.noise=True
    #backend3.noise_model=qristal.core.NoiseModel("default",backend3.qn)
    sample_size=10
    num_points =20
    seeds = load_seeds(file_name, num_seeds=sample_size)
    points_sets_samples_3 = datapoint_set_generator(random_generataor_with_fixed_clustering_distance, data_point_size=num_points, sample_size=sample_size,seeds=seeds)

    #results_3 = evaluate_results_of_lr_qaoa(backend_3, scheduler, points_sets_samples_3, num_points, num_points*2 ,qaoa_circ_generator=qaoa_circ_nv_center)
    results_3_lin = evaluate_results_of_lr_qaoa(backend_qiskit, scheduler_lin, points_sets_samples_3, num_points, num_points*2)
    results_3_exp_1 = evaluate_results_of_lr_qaoa(backend_qiskit, scheduler_exp_1_5, points_sets_samples_3, num_points, num_points*2)
    results_3_exp_2 = evaluate_results_of_lr_qaoa(backend_qiskit, scheduler_exp_2, points_sets_samples_3, num_points, num_points*2)
    results_3_exp_agp = evaluate_results_of_lr_qaoa(backend_qiskit, scheduler_exp_2, points_sets_samples_3, num_points, num_points*2,agp_operator=counter_adiabatic_term_of_qubo)
    #points_sets_samples_4 = datapoint_set_generator(blobs_points, data_point_size=26, sample_size=100)
    #results_4 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_4, 26, 52)

    x_feature = []
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_1])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_2])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_3])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_4])
    H_list = [construct_hamiltonian(i_point) for i_point in points_sets_samples_3]
    print("hamiltonian construction done\n")
    #H_spectral_gap = [calculate_energy_gap(i_matrix.toarray()) for i_matrix in H_list]
    # num_points=14, 10 samples
    H_spectral_gap = [2.155327288189863, 0.7619802255588972, 2.805019264304434, 7.7640526016621365, 2.137631266726892, 2.8093182976254134, 0.8350816575319477, 1.1236604770261067, 1.5568292782510653, 4.432877319832809] 
    x_feature.append(H_spectral_gap)
    x_feature.append(H_spectral_gap)
    x_feature.append(H_spectral_gap)
    x_feature.append(H_spectral_gap)



    y_feature = []
    #y_feature.append([i_result["probability"] for i_result in results_1])
    #y_feature.append([i_result["probability"] for i_result in results_2])
    #y_feature.append([i_result["probability"] for i_result in results_3])
    #y_feature.append([i_result["probability"] for i_result in results_4])
    y_feature.append([i_result["probability"] for i_result in results_3_lin])
    y_feature.append([i_result["probability"] for i_result in results_3_exp_1])
    y_feature.append([i_result["probability"] for i_result in results_3_exp_2])
    y_feature.append([i_result["probability"] for i_result in results_3_exp_agp])

    print(np.mean(y_feature[0]))
    print(np.mean(y_feature[1]))
    print(np.mean(y_feature[2]))
    print(np.mean(y_feature[3]))

    labels = ['lin','exp_1_5','exp_2','agp']
    axislabels = ['Modified Gap', 'Propability of finding the ground state']
    #save_path = "./blobs_data_set_with_exp_scheduler"
    save_path = None
    plot_results_in_scatter_points(x_feature, y_feature,labels,axislabels,save_path=save_path)

