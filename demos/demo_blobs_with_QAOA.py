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
from qiskit_optimization import QuadraticProgram
from qiskit_algorithms import QAOA
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms import QAOA
from qiskit.primitives import Estimator,Sampler
from qiskit_aer import Aer,AerSimulator
from qiskit.providers.basic_provider import BasicSimulator
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_optimization.translators import from_docplex_mp

import matplotlib.pyplot as plt

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0, seeds=None):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for i in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size,seed=seeds[i]),disconnection_prob))
    return points_set
    
def random_generataor_with_fixed_clustering_distance(n_points):
    '''generating a sample of random generator two clusters points '''
    return random_two_clusters_points(cluster_distance_scale=1, n_points=n_points)
    
def evaluate_results_of_lr_qaoa(backend, scheduler, points_samples, n_qubits, n_layers):
    '''
    evaluate the probability and mean value of applying lr-qaoa to all point
    '''
    results = []
    for sample_i in points_samples:
        results.append(sample_i.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_qubits, n_layers, scheduler, agp_operator=None))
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

def create_qubo_from_distance_matrix(distance_matrix):
    """Convert a distance matrix into a QUBO problem (e.g., for Max-Cut)."""
    num_nodes = distance_matrix.shape[0]
    mdl = Model("MaxCut")
    qubo_variables = mdl.binary_var_dict(range(num_vertices), name="x") 
    #for i in range(num_nodes):
    #    qubo.binary_var(name=f"x_{i}")

    # Define the objective function (Max-Cut formulation)
    objective = 0
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):  # Ensure unique pairs
            weight = distance_matrix[i, j]
            objective += weight * (qubo.variables[i] * (1 - qubo.variables[j]))
    qubo.minimize(objective)
    return qubo

def solve_qaoa(qubo):
    """Solve the QUBO problem using Qiskit's QAOA solver."""
    estimator = Estimator()
    sampler   = Sampler()
    qaoa = QAOA(sampler, reps=2, optimizer=COBYLA())  # 3 layers of QAOA
    optimizer = MinimumEigenOptimizer(qaoa)
    
    result = optimizer.solve(qubo)
    return result

def evaluate_results_of_qaoa(point_samples):
    for point in point_samples:
        #qubo = contruct_maxcut_model(point.qubo_matrix)
        sol, f_best, qubo = solve_maxcut(point.qubo_matrix)
        qaoa_result = solve_qaoa(from_docplex_mp(qubo))
        print(f'best value is {f_best}')
        print(f'best solution is ', sol)
        print("QAOA Solution:", qaoa_result)
        print(qaoa_result.min_eigen_solver_result.optimal_point)
        print(qaoa_result.min_eigen_solver_result.optimal_parameters)
        print("number of samples:", len(qaoa_result.raw_samples))
        print(qaoa_result.raw_samples[:5])

    return qaoa_result
if __name__ == "__main__":

   
    backend = AerSimulator(device='CPU')
    #backend = BasicSimulator()
    # choose the scheduler type: linear or exponential
    #scheduler = QAOAScheduler(LinearScheduler())
    scheduler = QAOAScheduler(ExponentialScheduler(k=3))

    file_name_pointsize_14 = './seeds_blobs_pointsize_14.txt'
    file_name_pointsize_18 = './seeds_blobs_pointsize_18.txt'
    #generate_and_save_seeds(num_seeds=200,filename=file_name_pointsize_14) # skip it if you already have the seeds
    #generate_and_save_seeds(num_seeds=200,filename=file_name_pointsize_18) # skip it if you already have the seeds

    sample_size = 1
    seeds_pointsize_14 = load_seeds(file_name_pointsize_14, num_seeds=sample_size)
    seeds_pointsize_18 = load_seeds(file_name_pointsize_18, num_seeds=sample_size)

    points_sets_samples_1 = datapoint_set_generator(blobs_points, data_point_size=10, sample_size=sample_size, seeds=seeds_pointsize_14)
    results_1 = evaluate_results_of_qaoa(points_sets_samples_1)

    #points_sets_samples_2 = datapoint_set_generator(blobs_points, data_point_size=18, sample_size=100)
    #results_2 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 18, 36)

    #points_sets_samples_3 = datapoint_set_generator(blobs_points, data_point_size=14, sample_size=100)
    #results_3 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_3, 14, 28)

    #points_sets_samples_4 = datapoint_set_generator(blobs_points, data_point_size=26, sample_size=100)
    #results_4 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_4, 26, 52)

    #x_feature = []
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_1])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_2])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_3])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_4])


    #y_feature = []
    #y_feature.append([i_result["probability"] for i_result in results_1])
    #y_feature.append([i_result["probability"] for i_result in results_2])
    #y_feature.append([i_result["probability"] for i_result in results_3])
    #y_feature.append([i_result["probability"] for i_result in results_4])
    
    #labels = ['point_size=22','point_size=18','point_size=14']
    #axislabels = ['Modified Gap', 'Propability of finding the ground state']
    #save_path = "./blobs_data_set_with_exp_scheduler"
    #save_path = None
    #plot_results_in_scatter_points(x_feature, y_feature,labels,axislabels,save_path=save_path)

