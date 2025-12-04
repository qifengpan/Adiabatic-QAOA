import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qaoa_circuit import *
from data_points import * 
from data_generator import *
from scheduler import *
from demo_empiricalRelation_hamiltoian_lapalican import *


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
    
def random_generataor_with_fixed_cluster_packness(n_points):
    '''generating a sample of random generator two clusters points '''
    cluster_distance_scale = np.random.rand()*5#uniform distribution in [0,3)
    scale = 0.1
    return random_unbalanced_two_clusters_points(cluster_distance_scale=cluster_distance_scale, scale = scale, n_points=n_points)
    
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
    scheduler = QAOAScheduler(ExponentialScheduler(k=3))
    #scheduler = QAOAScheduler(LinearScheduler())

    sample_size = 100
    #points_sets_samples_1 = datapoint_set_generator(random_generataor_with_fixed_cluster_packness, data_point_size=22, sample_size=100)
    #results_1 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_1, 22, 44)

    points_sets_samples_2 = datapoint_set_generator(random_generataor_with_fixed_cluster_packness, data_point_size=14, sample_size=sample_size)
    results_2 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 14, 28)

    H_list = [construct_hamiltonian(i_point) for i_point in points_sets_samples_2]
    H_spectral_gap = [calculate_H_spectral_gap(i_matrix.toarray()) for i_matrix in H_list]


    #points_sets_samples_3 = datapoint_set_generator(random_generataor_with_fixed_cluster_packness, data_point_size=14, sample_size=100)
    #results_3 = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_3, 14, 28)
    x_feature_gap = []
    x_feature_hamil = []
    #x_feature.append([i_points.calculate_qubo_eigenvalue_normalized_variance() for i_points in points_sets_samples_1])
    x_feature_gap.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_2])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_3])
    x_feature_hamil.append(H_spectral_gap)

    y_feature = []
    #y_feature.append([i_result["probability"] for i_result in results_1])
    y_feature.append([i_result["probability"] for i_result in results_2])
    #y_feature.append([i_result["probability"] for i_result in results_3])

    labels = ['point_size=18','point_size=14']
    axislabels = ['modified gap', 'propability of finding the ground state']
    #save_path = "./two_clusters_with_fixed_cluster_packness_exp_scheduler"
    plot_results_in_scatter_points(x_feature_gap, y_feature,labels,axislabels)
    plot_results_in_scatter_points(x_feature_hamil, y_feature,labels,axislabels)
    plot_results_in_scatter_points(x_feature_gap,x_feature_hamil,labels,axislabels)
    
    filtered_samples_high_prob  = [points_sets_samples_2[i] for i in range(sample_size) if y_feature[0][i]>0.5]
    filtered_samples_low_prob   = [points_sets_samples_2[i] for i in range(sample_size) if y_feature[0][i]<0.25]
    
    filtered_samples_high_prob_low_gap = [i_points for i_points in filtered_samples_high_prob if (i_points.calculate_laplacian_gap() < 0.25)]
    filtered_samples_high_prob_high_gap = [i_points for i_points in filtered_samples_high_prob if (i_points.calculate_laplacian_gap() > 0.8)]
    
    filtered_samples_low_prob_low_gap = [i_points for i_points in filtered_samples_low_prob if i_points.calculate_laplacian_gap() < 0.25 ]
    filtered_samples_low_prob_high_gap = [i_points for i_points in filtered_samples_low_prob if (i_points.calculate_laplacian_gap() > 0.8)]

    filtered_samples_high_prob_low_gap[0].plot_data()
    filtered_samples_high_prob_low_gap[0].plot_eigenvalue_spetrum()
    print(calculate_H_spectral_gap(construct_hamiltonian(filtered_samples_high_prob_low_gap[0])))
    filtered_samples_high_prob_high_gap[0].plot_data()
    filtered_samples_high_prob_high_gap[0].plot_eigenvalue_spetrum()
    print(calculate_H_spectral_gap(construct_hamiltonian(filtered_samples_high_prob_high_gap[0])))
    filtered_samples_low_prob_low_gap[0].plot_data()
    filtered_samples_low_prob_low_gap[0].plot_eigenvalue_spetrum()
    print(calculate_H_spectral_gap(construct_hamiltonian(filtered_samples_low_prob_low_gap[0])))
    filtered_samples_low_prob_high_gap[0].plot_data()
    filtered_samples_low_prob_high_gap[0].plot_eigenvalue_spetrum()
    print(calculate_H_spectral_gap(construct_hamiltonian(filtered_samples_low_prob_high_gap[0])))

