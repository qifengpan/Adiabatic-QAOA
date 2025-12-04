import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from qaoa_circuit import *
from data_points import *
from data_generator import *
from scheduler import *
from gauge_potential import counter_adiabatic_term_of_qubo

import time
import numpy as np
#import cupy as cp  # GPU-backed NumPy alternative
from qiskit_aer import Aer,AerSimulator
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo

import matplotlib.pyplot as plt
import pickle

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0,seeds=None):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for i in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size,seed=seeds[i]),disconnection_prob))
    return points_set
def random_generataor_with_fixed_clustering_distance(n_points,seed=None):
    return random_two_clusters_points(cluster_distance_scale=0.4, n_points=n_points,seed=seed)

def plot_results_as_contour_points(x,y,prob,save_path=None):
    '''
    plot the given x and y and prob as contour
    '''
    # Create meshgrid (indexing="ij" ensures correct shape)
    X, Y = np.meshgrid(x, y, indexing="ij")  
    
    # Plot contour
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(X, Y, prob, levels=20, cmap='viridis')  # Filled contour plot
    plt.colorbar(contour, label="Probability")
    plt.xlabel("layers-axis")
    plt.ylabel("delta-axis")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")  # Save figure with high resolution
        print(f"Figure saved to {save_path}")

    plt.show()

if __name__ == "__main__":
   
    backend = AerSimulator(device='CPU')
    n_points = 18
    #seed_cluster_distance_03 = 100
    seed_cluster_distance_04 = 1012
    test_data_points=DataPoint(random_generataor_with_fixed_clustering_distance(n_points=n_points,seed=seed_cluster_distance_04))
    print(f"selected set has a modified gap value: {test_data_points.calculate_laplacian_gap()}")
    #test_data_points.plot_data()
    delta_samples = np.linspace(0.05,1,20)
    layersize_samples = np.array([1,2,4,8,10])*n_points
    repeat = 5
    normal_results = np.zeros([len(layersize_samples),len(delta_samples)])
    cat_results = np.zeros([len(layersize_samples),len(delta_samples)])
    #print(exp_results.shape)
    for i in range(len(layersize_samples)):
        for j in range(len(delta_samples)):

            prob = 0
            prob_cat = 0
            scheduler_i = QAOAScheduler(LinearScheduler(del_beta=delta_samples[j],del_gamma=delta_samples[j]))
            for _ in range(repeat):
                normal_result = test_data_points.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_points, layersize_samples[i],scheduler_i)
                cat_result = test_data_points.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_points, layersize_samples[i],scheduler_i, agp_operator=counter_adiabatic_term_of_qubo)
                prob = prob + normal_result["probability"]
                prob_cat = prob_cat + cat_result["probability"]
            normal_results[i,j] = prob / repeat
            cat_results[i,j] = prob_cat / repeat    
        print(f"samples for layer= {layersize_samples[i]} finished")
    store_result_in_list = []
    #with open("store_contour_data_expo_scheduler_5_20.pkl","wb") as file:
    #    pickle.dump(store_result_in_list,file)
    plot_results_as_contour_points(layersize_samples,delta_samples,cat_results,save_path='diagram_lin_scheduler_two_cluster_fixed_dis_with_cad_clusterdistance_04')
    plot_results_as_contour_points(layersize_samples,delta_samples,normal_results,save_path='diagram_lin_scheduler_two_cluster_fixed_dis_without_cad_clusterdistance_04')
