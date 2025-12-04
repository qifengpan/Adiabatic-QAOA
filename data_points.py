import numpy as np
import random
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import eigvalsh,eigh
from qaoa_circuit import *
from OpenQAOA import FromDocplex2IsingModel
from sklearn.datasets import make_blobs, make_moons
import matplotlib.pyplot as plt

def calculate_energy_gap(matrix):
    """
    Calculate the gap for a given matrix.
    :param matrix: Input matrix (e.g., Hamiltonian matrix)
    :return: (smallest eigenvalue - second smallest eigenvalue)
    """
    eigenvalues = eigvalsh(matrix)
    smallest_absolute_einval = eigenvalues[np.argmin(eigenvalues)]
    second_smallest_absolute_einval = eigenvalues[np.argsort(eigenvalues)[1]]
    return abs(smallest_absolute_einval - second_smallest_absolute_einval)


def calculate_gap(matrix):
    """
    Calculate the gap for a given matrix.
    :param matrix: Input matrix (e.g., Laplacian or QUBO matrix)
    :return: (largest eigenvalue - second largest eigenvalue)/largest eigenvalu
    """
    eigenvalues = eigvalsh(matrix)
    largest_absolute_einval = eigenvalues[np.argmax(abs(eigenvalues))]
    second_largest_absolute_einval = eigenvalues[np.argsort(abs(eigenvalues))[-2]]
    return (largest_absolute_einval - second_largest_absolute_einval) / largest_absolute_einval

def calculate_general_gap(matrix):
    """
    Calculate the gap for a given matrix.
    :param matrix: Input matrix (e.g., Laplacian or QUBO matrix)
    :return: (largest eigenvalue - second largest eigenvalue)/largest eigenvalu
    """
    eigenvalues = np.sort(abs(eigvalsh(matrix)))
    largest_distance = np.max(np.diff(eigenvalues))
    total_range = eigenvalues[-1] - eigenvalues[0]
    return abs(largest_distance) / abs(total_range) if total_range != 0 else 0


def calculate_spectral_gap(matrix):
    """
    Calculate the gap for a given matrix.
    param:
        matrix: Input matrix (e.g., Laplacian or QUBO matrix)
    return: 
        (smallest non zero eigenvalue)/largest eigenvalu
    """
    eigenvalues = eigvalsh(matrix)
    non_zero_eigenvalues = eigenvalues[np.abs(eigenvalues) > 1e-10]
    
    smallest_non_zero_eigenvalue = np.min(abs(non_zero_eigenvalues))
    largest_absolute_einval = abs(eigenvalues[np.argmax(abs(eigenvalues))])

    return (smallest_non_zero_eigenvalue) / largest_absolute_einval

def calculate_matrix_eigenvalue_variance(matrix):
    """
    Calculate the normalized eigenvalue variance for a given matrix.
    param:
        matrix: Input matrix (e.g., Laplacian or QUBO matrix)
    return:
        variance of normalized eigenvalues
    """
    eigenvalues = eigvalsh(matrix)
    eigenvalues = eigenvalues/max(abs(eigenvalues))
    
    N = len(eigenvalues)
    mean = eigenvalues.sum()/N
    distance_sq = (eigenvalues-mean)**2
    var = distance_sq.sum()/N

    return var

def calculate_cluster_metric(matrix):
    '''
    calculate c = (IPR-1/n)/(1-1/n) IPR=\sum(u^2)/\sum(u)^2
    '''
    n = matrix.shape[0]
    eigenvalues = abs(eigvalsh(matrix))
    sum_eigvalue= sum(eigenvalues)
    sum_of_square_eigval = sum(eigenvalues**2)
    c = (sum_of_square_eigval/sum_eigvalue**2-1/n)/(1-1/n)
    return c

def calculate_entropy_metric(matrix):
    '''
    calculate c = 1-H/ln(n), H = -\sum(p_i*ln(p_i) p_i = u_i/\sum(u)
    '''
    n = matrix.shape[0]
    eigenvalues = abs(eigvalsh(matrix))
    sum_eigvalue= sum(eigenvalues)
    p = eigenvalues/sum_eigvalue
    H = -sum(p*np.log(p))
    c = 1 - H/np.log(n)
    return c

def objective_func(matrix, x):
    
    zahl_bits = matrix.shape[0]
    objective=0.0
    for i in range(zahl_bits):
        for j in range(zahl_bits):
            objective+=matrix[i,j]*(x[i]*x[j])
    return objective

def calculate_cheeger_constant(matrix, is_laplacian=True):
    """
    Compute the Cheeger constant for a weighted graph given its Laplacian or distance matrix.

    Parameters:
    - matrix (numpy.ndarray): Laplacian matrix or distance matrix.
    - is_laplacian (bool): If True, the input is a Laplacian; if False, it's a distance matrix.

    Returns:
    - float: Approximate Cheeger constant.
    """
    n = matrix.shape[0]

    # Convert distance matrix to adjacency and then Laplacian if needed
    if not is_laplacian:
        A = np.zeros_like(matrix)
        np.fill_diagonal(matrix, np.inf)  # Prevent self-loops
        A[matrix > 0] = 1.0 / matrix[matrix > 0]  # Weighted adjacency: inverse distance
        D = np.diag(A.sum(axis=1))  # Degree matrix
        L = D - A  # Laplacian
    else:
        L = matrix
        D = np.diag(L.diagonal())  # Degree matrix
        A = D - L  # Adjacency matrix

    # Compute smallest nonzero eigenvalue of the Laplacian
    eigenvalues, eigenvectors = eigh(L)
    lambda_2 = eigenvalues[1]  # Second smallest eigenvalue

    # Use Fiedler vector (second eigenvector) for partitioning
    fiedler_vector = eigenvectors[:, 1]
    sorted_indices = np.argsort(fiedler_vector)

    # Compute Cheeger ratio for different cuts
    best_h = np.inf
    vol_G = np.sum(D)
    
    for i in range(1, n // 2 + 1):
        S = sorted_indices[:i]
        S_bar = sorted_indices[i:]
        
        vol_S = np.sum(D[S, S])
        cut_S = np.sum(A[S, :][:, S_bar])
        
        h_S = cut_S / min(vol_S, vol_G - vol_S)
        best_h = min(best_h, h_S)

    return best_h


class DataPoint:
    def __init__(self, data_points, disconnect_prob=0):
        """
        Initialize the DataPoint class with random 2D points.
        :param data_points: 2D data points
        :param dimension: Dimension of the points
        """
        self.original_data = data_points
        self.disconnect_prob = disconnect_prob
        self.distance_matrix = self._generate_distance_matrix()
        if disconnect_prob>0:
            self._randomly_disconnect_points()
        self.qubo_matrix = self._generate_qubo_matrix()
        self.hamiltonian_as_matrix = None

    def _generate_distance_matrix(self):
        """
        Generate the distance matrix from the original data.
        """
        self.distance_matrix = squareform(pdist(self.original_data))  # Compute pairwise distances
        return self.distance_matrix

    def _randomly_disconnect_points(self, seed=None):
        """
        randomly disconnect points with the representation of distance matrix
        """
        n = self.distance_matrix.shape[0]
        rng = np.random.default_rng(seed)
        if self.disconnect_prob>0.0:
            random_mask = rng.random((n,n))< self.disconnect_prob
            
            np.fill_diagonal(random_mask,0)

            symmetric_mask = np.triu(random_mask,k=1)+np.triu(random_mask,k=1).T

            self.distance_matrix[symmetric_mask==1] = 0
        return

    def _generate_qubo_matrix(self):
        """
        Generate the QUBO matrix from the distance matrix.
        Set all diagonal elements to zero and reverse the sign of all other elements.
        """
        self.qubo_matrix = self.distance_matrix.copy()
        self.qubo_matrix = -(np.diag(sum(self.qubo_matrix))-self.qubo_matrix)
        return self.qubo_matrix

    def calculate_laplacian_gap(self):
        """
        Calculate the spectral gap for the Laplacian matrix of the distance matrix.
        return: Spectral gap of the Laplacian matrix
        """
        return calculate_gap(self.qubo_matrix)

    def calculate_hamiltonian_engery_gap(self):
        return calculate_energy_gap(self.hamiltonian_as_matrix)

    def calculate_laplacian_spectral_gap(self):
        return calculate_spectral_gap(self.qubo_matrix)

    def calculate_hamiltonian_spectral_gap(self):

        return calculate_spectral_gap(self.hamiltonian_as_matrix)

    def calculate_qubo_cluster_metric(self):
        return calculate_entropy_metric(self.qubo_matrix)

    def calculate_qubo_eigenvalue_normalized_variance(self):
        return calculate_matrix_eigenvalue_variance(self.qubo_matrix)
    
    def calculate_graph_cheeger_constant(self):
        return calculate_cheeger_constant(self.qubo_matrix, is_laplacian=True)
    def plot_data(self):
        '''Plot constructed points''' 
#         if ax is None:
#             _, ax = plt.subplots()
        plt.scatter(self.original_data[:, 0], self.original_data[:, 1], alpha=0.7, edgecolor="k")
        plt.title(f"original data points")
        plt.axis("equal")
        plt.show()
    def plot_eigenvalue_spetrum(self):
        """
        illustrate how eigenvalues of QUBO matrix are distributed among the axis
        """
        plt.figure(figsize=(6,6))
        plt.axhline(0,color='black',linewidth=0.5)
        plt.axvline(0,color='black',linewidth=0.5)
        
        eigenvalues = np.linalg.eigvals(self.qubo_matrix)
        plt.scatter(eigenvalues.real, eigenvalues.imag, s=10)

        plt.xlabel('Real Part')
        plt.ylabel('Imaginary Part')
        plt.legend()
        plt.title('Eigenvalue Spectrum of QUBO Matrix')
        plt.show()

    def get_hamiltonian(self):
        sol, f_best, mdl = solve_maxcut(self.qubo_matrix)
        print(sol)
        ising_hamiltonian = FromDocplex2IsingModel(mdl).ising_model

        max_weight = max(ising_hamiltonian.weights) # Normalization
        normalized_hamiltonian = {tuple(i) : w / max_weight for i, w in zip(ising_hamiltonian.terms, ising_hamiltonian.weights) if abs(w) > 1e-9}
        return sol, normalized_hamiltonian

    def use_lr_qaoa_solve_corresponding_max_cut_problem(self,backend, n_qubits, n_layers, scheduler, qaoa_circ_generator=None, n_shots=2**10, agp_operator=None):
        """Evaluate the hamiltonian of given distance matrix and run LR-QAOA according to the hamiltonian"""
        if qaoa_circ_generator==None:
            qaoa_circ_generator=qaoa_circ_qiskit
        sol, normalized_hamiltonian = self.get_hamiltonian()
        samples, depth= qaoa_circ_generator(backend, normalized_hamiltonian, scheduler, n_layers, n_qubits, n_shots, agp_operator=agp_operator)
        results= objective_maxcut(samples,self.qubo_matrix,sol)
        return results

