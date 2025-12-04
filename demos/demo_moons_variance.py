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

if __name__ == "__main__":

   
    backend = AerSimulator(device='CPU')
    scheduler = QAOAScheduler(LinearScheduler(del_beta=0.4,del_gamma=0.4))
    #scheduler = QAOAScheduler(ExponentialScheduler(del_beta=0.4,del_gamma=0.4,k=2))

    points_sets_samples_1 = datapoint_set_generator(moons_points, data_point_size=22, sample_size=1)
    results_1 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_1, 22, 44)

    points_sets_samples_2 = datapoint_set_generator(moons_points, data_point_size=18, sample_size=1)
    results_2 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 18, 36)

    points_sets_samples_3 = datapoint_set_generator(moons_points, data_point_size=14, sample_size=1)
    results_3 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_3, 14, 28)

    points_sets_samples_4 = datapoint_set_generator(moons_points, data_point_size=26, sample_size=1)
    results_4 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_4, 26, 52)

    points_sets_samples_5 = datapoint_set_generator(moons_points, data_point_size=30, sample_size=1)
    results_5 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_5, 30, 60)


    x_feature = []
    x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_1])
    x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_2])
    x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_3])
    x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_4])
    x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_5])

    y_feature = []
    y_feature.append([i_result["probability"] for i_result in results_1])
    y_feature.append([i_result["probability"] for i_result in results_2])
    y_feature.append([i_result["probability"] for i_result in results_3])
    y_feature.append([i_result["probability"] for i_result in results_4])
    y_feature.append([i_result["probability"] for i_result in results_5])
    
    labels = ['point_size=22','point_size=18','point_size=14','point_size=26','point_size=30']
    axislabels = ['modified gap', 'propability of finding the ground state']
    #save_path = "./moons_data_set_with_linear_scheduler"
    save_path = None
    plot_results_in_scatter_points(x_feature, y_feature,labels,axislabels,save_path=save_path)

