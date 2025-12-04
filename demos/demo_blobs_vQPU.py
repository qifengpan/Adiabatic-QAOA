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

import qristal

from qiskit_aer.noise import NoiseModel, depolarizing_error, pauli_error, amplitude_damping_error

import matplotlib.pyplot as plt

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

if __name__ == "__main__":

    file_name = './seeds_blobs_pointsize_18.txt'
    backend_qiskit = AerSimulator(device='CPU')
    #backend = BasicSimulator()
    # choose the scheduler type: linear or exponential
    scheduler = QAOAScheduler(LinearScheduler())
    #scheduler = QAOAScheduler(PolynomialScheduler())
    #scheduler = QAOAScheduler(ExponentialScheduler(k=3))
   
    model_qk=NoiseModel()
    # Depolarization error for single-qubit gates
    prob_depol_target = 0.00002
    # state of the art: https://qir.mit.edu/benchmarking/
    prob_depol_nv = 0.0001
    prob_depol_sc = 0.0003

    prob_depol = prob_depol_target
    error_gate1 = depolarizing_error(prob_depol, 1)
    model_qk.add_all_qubit_quantum_error(error_gate1, ["rx", "ry", "rz"])
    
    # Bit flip errors for two-qubit gate
    prob_bit_flip_target = 0.00003
    #state of the art
    prob_bit_flip_nv = 0.008
    prob_bit_flip_sc = 0.003

    prob_bit_flip = prob_bit_flip_target
    error_gate2 = pauli_error([('X', prob_bit_flip), ('I', 1 - prob_bit_flip)]).tensor(
        pauli_error([('I', 1)])
    )
    model_qk.add_all_qubit_quantum_error(error_gate2, ["rzz"])

    backend_qiskit_noisy = AerSimulator(noise_model=model_qk)
    backendQB = qristal.core.session()
    backendQB.sn=1024
    backendQB.qn=18
    backendQB.acc="aer"
    #backendQB.noise=True
    #backendQB.noise_model=qristal.core.NoiseModel("default",backend3.qn)
    sample_size=10
    num_points =10
    seeds = load_seeds(file_name, num_seeds=sample_size)


    points_sets_samples = datapoint_set_generator(random_generataor_with_fixed_clustering_distance, data_point_size=num_points, sample_size=sample_size,seeds=seeds)
    results_qiskit = evaluate_results_of_lr_qaoa(backend_qiskit, scheduler, points_sets_samples, num_points, num_points*2, qaoa_circ_generator=qaoa_circ_qiskit)
    results_qiskit_counter = evaluate_results_of_lr_qaoa(backend_qiskit, scheduler, points_sets_samples, num_points, num_points*2, qaoa_circ_generator=qaoa_circ_qiskit, agp_operator=counter_adiabatic_term_of_qubo)

    ##results_QB = evaluate_results_of_lr_qaoa(backendQB, scheduler, points_sets_samples, num_points, num_points*2, qaoa_circ_generator=qaoa_circ_nv_center)
    results_qiskit_noisy = evaluate_results_of_lr_qaoa(backend_qiskit_noisy, scheduler, points_sets_samples, num_points, num_points*2, qaoa_circ_generator=qaoa_circ_qiskit)
    results_qiskit_noisy_counter = evaluate_results_of_lr_qaoa(backend_qiskit_noisy, scheduler, points_sets_samples, num_points, num_points*2, qaoa_circ_generator=qaoa_circ_qiskit, agp_operator=counter_adiabatic_term_of_qubo)




    x_feature = []
    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples])
    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples])
    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples])
    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples])


    y_feature = []
    y_feature.append([i_result["probability"] for i_result in results_qiskit])
    y_feature.append([i_result["probability"] for i_result in results_qiskit_counter])
    y_feature.append([i_result["probability"] for i_result in results_qiskit_noisy])
    y_feature.append([i_result["probability"] for i_result in results_qiskit_noisy_counter])
    
    labels = ['result_qiskit','result_agp_term','result_noisy','result_noisy_agp_term']
    axislabels = ['Modified Gap', 'Propability of finding the ground state']
    #save_path = "./blobs_data_set_with_exp_scheduler"
    save_path = None
    plot_results_in_scatter_points(x_feature, y_feature,labels,axislabels,save_path=save_path)

