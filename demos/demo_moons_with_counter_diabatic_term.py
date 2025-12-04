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
from qiskit_aer import Aer,AerSimulator,UnitarySimulator
from qiskit.providers.basic_provider import BasicSimulator
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo

import matplotlib.pyplot as plt

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0, seeds=None):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for i in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size,seed=seeds[i]),disconnection_prob))
    return points_set
  
def evaluate_results_of_lr_qaoa(backend, scheduler, points_samples, n_qubits, n_layers, agp_operator=None):
    '''
    evaluate the probability and mean value of applying lr-qaoa to all point
    '''
    results = []
    for sample_i in points_samples:
        results.append(sample_i.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_qubits, n_layers, scheduler, agp_operator=agp_operator))
    return results

def random_generataor_with_fixed_clustering_distance(n_points,seed=None):
    '''generating a sample of random generator two clusters points '''
    rng = np.random.default_rng(seed)
    scale = (rng.random(),rng.random())#define packness of each cluster using a random number
    return random_two_clusters_points(cluster_distance_scale=2, scale=scale, n_points=n_points,seed=seed)



def plot_results_in_scatter_points(x,y,labels,axislabels,save_path=None):
    '''
    plot the given x and y as scatter points
    '''
    markers = ['o', 's', '^', 'D', 'P', '*', 'X', 'v', 'p', 'h']
    for i in range(len(x)):
        plt.scatter(x[i], y[i], label=labels[i], marker=markers[i % len(markers)],zorder=3)
    plt.xlabel(axislabels[0])
    plt.ylabel(axislabels[1])
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")  # Save figure with high resolution
        print(f"Figure saved to {save_path}")
    plt.show()

if __name__ == "__main__":

   
    #backend = AerSimulator(device='CPU',method='statevector')
    backend = AerSimulator(device='CPU')
    #backend = UnitarySimulator(device='CPU')
    #backend = Aer.get_backend('statevector_simulator')
    #backend = BasicSimulator()
    # choose the scheduler type: linear or exponential
    backend.set_options(max_parallel_threads=0, max_parallel_experiments=0)
    #scheduler = QAOAScheduler(PolynomialScheduler(del_beta=0.5, del_gamma=0.5))
    scheduler = QAOAScheduler(LinearScheduler(del_beta=0.5, del_gamma=0.5))
    #scheduler = QAOAScheduler(ExponentialScheduler(del_beta=0.5, del_gamma=0.5,k=3))
    #scheduler = QAOAScheduler(SigmoidScheduler(del_beta=0.5, del_gamma=0.5,n=2))
    

    file_name_pointsize_14 = './seeds_blobs_pointsize_14.txt'
    file_name_pointsize_18 = './seeds_blobs_pointsize_18.txt'
    #generate_and_save_seeds(num_seeds=200,filename=file_name_pointsize_14) # skip it if you already have the seeds
    #generate_and_save_seeds(num_seeds=200,filename=file_name_pointsize_18) # skip it if you already have the seeds

    sample_size = 100
    seeds_pointsize_14 = load_seeds(file_name_pointsize_14, num_seeds=sample_size)
    seeds_pointsize_18 = load_seeds(file_name_pointsize_18, num_seeds=sample_size)

    points_sets_samples_1 = datapoint_set_generator(moons_points, data_point_size=14, sample_size=sample_size,seeds=seeds_pointsize_14)
    points_sets_samples_1[0].plot_data()
    #filtered_samples = [i_points for i_points in points_sets_samples_1 if i_points.calculate_laplacian_gap() > 0.4]
    #filtered_samples[0].plot_eigenvalue_spetrum()
    results_1_without_agp = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_1, 14, 28)
    #results_1_without_agp = evaluate_results_of_lr_qaoa(backend, scheduler,filtered_samples, 14, 28)
    results_1_with_agp    = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_1, 14, 28, agp_operator=counter_adiabatic_term_of_qubo)
    #results_1_with_agp    = evaluate_results_of_lr_qaoa(backend, scheduler,filtered_samples, 14, 28, agp_operator=counter_adiabatic_term_of_qubo)
    
    #points_sets_samples_2 = datapoint_set_generator(blobs_points, data_point_size=18, sample_size=100,seeds=seeds_pointsize_18)
    #points_sets_samples_2 = datapoint_set_generator(blobs_points, data_point_size=18, sample_size=sample_size,seeds=seeds_pointsize_18)
    #results_2_without_agp = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 18, 36)
    #results_2_with_agp = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples_2, 18, 36, agp_operator=counter_adiabatic_term_of_qubo)
    #
    #
    x_feature = []
    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_1])
    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_1])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_2])
    #x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples_2])

    y_feature = []
    y_feature.append([i_result["probability"] for i_result in results_1_with_agp])
    y_feature.append([i_result["probability"] for i_result in results_1_without_agp])
    #y_feature.append([i_result["probability"] for i_result in results_2_with_agp])
    #y_feature.append([i_result["probability"] for i_result in results_2_without_agp])
   
    labels = ['with_agp pointsize=14','without_agp pointsize=14']
    #labels = ['with_agp pointsize=14','without_agp pointsize=14','with_agp pointsize=18','without_agp pointsize=18']
    axislabels = ['Modified Gap', 'Propability of finding the ground state']
    ##save_path = "./moons_data_set_counter_adiabatic_term_with_exp_scheduler"
    save_path = None
    plot_results_in_scatter_points(x_feature, y_feature,labels,axislabels,save_path=save_path)
        
