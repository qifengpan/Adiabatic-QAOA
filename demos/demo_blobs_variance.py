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

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for _ in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size),disconnection_prob))
    return points_set
    
def random_generataor_with_fixed_clustering_distance(n_points):
    '''generating a sample of random generator two clusters points '''
    return random_two_clusters_points(cluster_distance_scale=2, n_points=n_points)
    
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

if __name__ == "__main__":

   
    backend = AerSimulator(device='CPU')
    #backend = BasicSimulator()
    # choose the scheduler type: linear or exponential
    scheduler = QAOAScheduler(LinearScheduler())
    #scheduler = QAOAScheduler(ExponentialScheduler(k=3))



    points_sets_samples_1 = datapoint_set_generator(blobs_points, data_point_size=22, sample_size=10)
    #results_1 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_1, 22, 66)
    results_1 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_1, 22, 44)
    
    points_sets_samples_2 = datapoint_set_generator(blobs_points, data_point_size=18, sample_size=10)
    #results_2 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 18, 52)
    results_2 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 18, 36)

    points_sets_samples_3 = datapoint_set_generator(blobs_points, data_point_size=14, sample_size=10)
    #results_3 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_3, 14, 36)
    results_3 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_3, 14, 28)

    #points_sets_samples_4 = datapoint_set_generator(blobs_points, data_point_size=26, sample_size=100)
    #results_4 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_4, 26, 52)

    x_feature = []
    x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_1])
    x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_2])
    x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_3])
    #x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_4])


    y_feature = []
    y_feature.append([i_result["probability"] for i_result in results_1])
    y_feature.append([i_result["probability"] for i_result in results_2])
    y_feature.append([i_result["probability"] for i_result in results_3])
    #y_feature.append([i_result["probability"] for i_result in results_4])
    
    labels = ['point_size=22','point_size=18','point_size=14','point_size=26']
    axislabels = ['Eigenvalue Variance', 'Propability of finding the ground state']
    #save_path = "./blobs_data_set_with_exp_scheduler"
    save_path = None
    plot_results_in_scatter_points(x_feature, y_feature,labels,axislabels,save_path=save_path)

