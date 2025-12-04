import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qaoa_circuit import *
from data_points import * 
from data_generator import *
from scheduler import *
from demo_empiricalRelation_hamiltoian_lapalican import *
from gauge_potential import *


import time
import numpy as np
#import cupy as cp  # GPU-backed NumPy alternative
from qiskit_aer import Aer,AerSimulator,QasmSimulator
#from qiskit_aer.noise import NoiseModel
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo
import qiskit_aer.noise as noise
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

import matplotlib.pyplot as plt


def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0, seeds=None):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for i in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size,seed=seeds[i]),disconnection_prob))
    return points_set

def random_generataor_with_fixed_cluster_packness(n_points,seed=None):
    '''generating a sample of random generator two clusters points '''
    rng = np.random.default_rng(seed)
    cluster_distance_scale = rng.random()*5#uniform distribution in [0,3)
    scale = 0.1
    return random_unbalanced_two_clusters_points(cluster_distance_scale=cluster_distance_scale, scale = scale, n_points=n_points,seed=seed)
    
def evaluate_results_of_lr_qaoa(backend, scheduler, points_samples, n_qubits, n_layers, agp_operator=None):
    '''
    evaluate the probability and mean value of applying lr-qaoa to all point
    '''
    results = []
    for sample_i in points_samples:
        results.append(sample_i.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_qubits, n_layers, scheduler,agp_operator=agp_operator))
    return results

def define_noise_model(prob_1_qubit_gate=0.001, prob_2_qubit_gate=0.01):

    # Depolarizing quantum errors
    error_1 = noise.depolarizing_error(prob_1_qubit_gate, 1)
    error_2 = noise.depolarizing_error(prob_2_qubit_gate, 2)
    
    # Add errors to noise model
    noise_model = noise.NoiseModel()
    noise_model.add_all_qubit_quantum_error(error_1, ['u1', 'u2', 'u3'])
    noise_model.add_all_qubit_quantum_error(error_2, ['cx'])

    return noise_model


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

   
    ideal_backend = QasmSimulator(device='CPU')

    noise_model = define_noise_model(prob_1_qubit_gate=0.1, prob_2_qubit_gate=0.1)
    #real_backend= provider.get_backend('ibmq_mumbai')
    #noise_model = NoiseModel.from_backend(real_backend)
    print(noise_model)
    #noisy_backend = AerSimulator(device='CPU', noise_model=noise_model)
    noisy_backend = QasmSimulator(device='CPU', noise_model=noise_model)
    #noisy_backend = FakeManilaV2()
    scheduler = QAOAScheduler(ExponentialScheduler(k=3))
    #scheduler = QAOAScheduler(LinearScheduler())
    sample_size = 100
    file_name_pointsize_14 = './seeds_blobs_pointsize_14.txt'
    seeds_pointsize_14 = load_seeds(file_name_pointsize_14, num_seeds=sample_size)

    points_sets_samples = datapoint_set_generator(blobs_points, data_point_size=14, sample_size=sample_size,seeds=seeds_pointsize_14)

    results_with_noise = evaluate_results_of_lr_qaoa(noisy_backend, scheduler, points_sets_samples, 14, 28, agp_operator=None)
    results_with_ideal = evaluate_results_of_lr_qaoa(ideal_backend, scheduler, points_sets_samples, 14, 28, agp_operator=None)

    x_feature_gap = []
    x_feature_gap.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples])
    x_feature_gap.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples])

    y_feature = []
    y_feature.append([i_result["probability"] for i_result in results_with_noise])
    y_feature.append([i_result["probability"] for i_result in results_with_ideal])

    labels = ['noisy backend','ideal backend']
    axislabels = ['modified gap', 'propability of finding the ground state']
    #save_path = "./two_clusters_with_fixed_cluster_packness_exp_scheduler"
    plot_results_in_scatter_points(x_feature_gap, y_feature,labels,axislabels)

