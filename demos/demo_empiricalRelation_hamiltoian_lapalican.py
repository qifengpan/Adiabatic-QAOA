import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_points import *
from data_generator import *


import time
import numpy as np
import cupy as cp

from qiskit import QuantumCircuit

from scipy.sparse import kron, identity, csc_matrix
#from qutip import tensor, sigmaz, sigmax, indentity, qeye

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0, seeds=None):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for i in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size,seed=seeds[i]),disconnection_prob))
    return points_set

def random_generataor_with_unbalanced_fixed_cluster_packness(n_points,seed=None):
    '''generating a sample of random generator two clusters points '''
    rng = np.random.default_rng(seed)
    cluster_distance_scale = rng.random()*3#uniform distribution in [0,3)
    scale = 0.1
    return random_unbalanced_two_clusters_points(cluster_distance_scale=cluster_distance_scale, scale = scale, n_points=n_points,seed = seed)


def random_generataor_with_fixed_clustering_distance(n_points,seed=None):
    '''generating a sample of random generator two clusters points '''
    rng = np.random.default_rng(seed)
    scale = (rng.random(),rng.random())#define packness of each cluster using a random number
    return random_two_clusters_points(cluster_distance_scale=3, scale=scale, n_points=n_points,seed=seed)

def calculate_H_spectral_gap(matrix):
    """
    Calculate the gap for a given matrix.
    :param matrix: Input matrix (e.g., Laplacian or QUBO matrix)
    return: (smallest non zero eigenvalue)/largest eigenvalu
    """
    eigenvalues = cp.linalg.eigvalsh(cp.array(matrix))
    unique_vals = np.unique(eigenvalues)


    smallest_eigenvalue = unique_vals[0]
    second_smallest_eigenvalue = unique_vals[1]
    largest_absolute_einval = unique_vals[-1]

    return cp.asnumpy((second_smallest_eigenvalue-smallest_eigenvalue) / (largest_absolute_einval-smallest_eigenvalue))
    #return (second_smallest_eigenvalue-smallest_eigenvalue)


def pauli_z():
    return np.array([[1, 0], [0, -1]], dtype=complex)

def identity_2():
    return np.eye(2, dtype=complex)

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

def plot_results_in_scatter_points(x,y,labels=None,axislabels=None,save_path=None):
    '''
    plot the given x and y as scatter points
    '''
    plt.scatter(x, y, label=labels, zorder=3)
    plt.xlabel("modified gap")
    plt.ylabel("spetral gap of H")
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

if __name__ == "__main__":

    file_name = './seeds_fixed_clustering_distance_pointsize_22.txt'
    #generate_and_save_seeds(num_seeds=100,filename=file_name) # skip it if you already have the seeds
    seeds = load_seeds(file_name, num_seeds=200)
    points_sets_samples_1 = datapoint_set_generator(random_generataor_with_unbalanced_fixed_cluster_packness, data_point_size=14, sample_size=100, seeds=seeds)

    H_list = [construct_hamiltonian(i_point) for i_point in points_sets_samples_1]
    H_spectral_gap = [calculate_H_spectral_gap(i_matrix.toarray()) for i_matrix in H_list]

    matrix_modified_gap = [i_points.calculate_laplacian_gap() for i_points in points_sets_samples_1]
    cheeger_constant = [i_points.calculate_graph_cheeger_constant() for i_points in points_sets_samples_1]
    plot_results_in_scatter_points(matrix_modified_gap, H_spectral_gap)
    plot_results_in_scatter_points(matrix_modified_gap, cheeger_constant)

