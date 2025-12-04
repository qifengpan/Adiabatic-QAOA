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
    
def evaluate_results_of_lr_qaoa(backend, scheduler, points_samples, n_qubits, n_layers,qaoa_circ_generator=None):
    '''
    evaluate the probability and mean value of applying lr-qaoa to all point
    '''
    results = []
    for sample_i in points_samples:
        results.append(sample_i.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_qubits, n_layers, scheduler, qaoa_circ_generator=qaoa_circ_generator, agp_operator=None))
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
    #scheduler = QAOAScheduler(ExponentialScheduler(k=3))
    
    backendQB = qristal.core.session()
    backendQB.sn=1024
    backendQB.qn=10
    #backendQB.acc = "qpp"
    backendQB.remote_backend_database_path = "./remote_backends.yaml"
    backendQB.acc="vqpu0"
    #backendQB.acc="qb-statevector-gpu"

    #backendQB.noise=True
    #backendQB.noise_model=qristal.core.NoiseModel("default",backend3.qn)
    sample_size=10
    num_points =10
    seeds = load_seeds(file_name, num_seeds=sample_size)


    points_sets_samples = datapoint_set_generator(random_generataor_with_fixed_clustering_distance, data_point_size=num_points, sample_size=sample_size,seeds=seeds)
    results_qiskit = evaluate_results_of_lr_qaoa(backend_qiskit, scheduler, points_sets_samples, num_points, num_points*2, qaoa_circ_generator=qaoa_circ_qiskit)
    results_QB = evaluate_results_of_lr_qaoa(backendQB, scheduler, points_sets_samples, num_points, num_points*2, qaoa_circ_generator=qaoa_circ_nv_center)


    x_feature = []
    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples])
    x_feature.append([i_points.calculate_laplacian_gap() for i_points in points_sets_samples])



    y_feature = []
    y_feature.append([i_result["probability"] for i_result in results_qiskit])
    y_feature.append([i_result["probability"] for i_result in results_QB])
    
    labels = ['result_qiskit','result_QB']
    axislabels = ['Modified Gap', 'Propability of finding the ground state']
    #save_path = "./blobs_data_set_with_exp_scheduler"
    save_path = None
    plot_results_in_scatter_points(x_feature, y_feature,labels,axislabels,save_path="scatter.png")

