from abc import ABC, abstractmethod
import numpy as np

class SchedulerStrategy(ABC):
    """Abstract base class for scheduling strategies."""

    @abstractmethod
    def compute(self, p):
        pass

    @abstractmethod
    def compute_time_derivative_gamma(self,t):
        pass

class ExponentialScheduler(SchedulerStrategy):
    def __init__(self, del_beta=0.5, del_gamma=0.5, k=1.0):
        self.del_beta = del_beta
        self.del_gamma = del_gamma
        self.k = k

    def compute(self, t):
        beta=self.del_beta * (1 - np.exp(-self.k * (1 - t)))
        gamma=self.del_gamma * np.exp(-self.k * (1 - t) )
        return beta, gamma
    def compute_time_derivative_gamma(self,t):
        """
        t = i/p, i is the current layer, p is layer numbers
        return analytical result
        """
        return self.del_gamma*self.k*np.exp(-self.k*(1-t))

class LinearScheduler(SchedulerStrategy):
    def __init__(self, del_beta=0.5, del_gamma=0.5):
        self.del_beta  = del_beta
        self.del_gamma = del_gamma

    def compute(self, t):
        """
        t = i/p, i is the current layer, p is layer numbers
        """
        beta=(1.-t)*self.del_beta
        gamma=t*self.del_gamma
        return beta, gamma
    def compute_time_derivative_gamma(self,t):
        return self.del_gamma

class PolynomialScheduler(SchedulerStrategy):
    """
    f(t) = -2t^3+3t^2
    the main purpose of this scheduler is imposing to eliminate the Adiabatic term with in time step 0 and 1.
    The H(t) = f(t)H_ising + (1-f(t))H_mixing + df/dt \alpha(t)H_ad
    H_ad disappears only under the condition df/dt(0)=df/dt(1)=0
    """
    def __init__(self, del_beta=0.5, del_gamma=0.5):
        self.del_beta = del_beta
        self.del_gamma = del_gamma

    def compute(self, t):
        #f_t = -2*t**3+3*t**2
        f_t = 6*t**5-15*t**4+10*t**3
        beta=self.del_beta * (1 - f_t) 
        gamma=self.del_gamma * (f_t)
        return beta, gamma
    def compute_time_derivative_gamma(self,t):
        """
        t = i/p, i is the current layer, p is layer numbers
        return analytical result
        """
        #df_dt = -6*t**2+6*t
        df_dt = 30*t**4-60*t**3+30*t**2
        return self.del_gamma*df_dt

class SigmoidScheduler(SchedulerStrategy):
    def __init__(self, del_beta=0.5, del_gamma=0.5, n = 2):
        self.del_beta = del_beta
        self.del_gamma = del_gamma
        self.n = n

    def compute(self, t):
        f_t = t**self.n/(t**self.n+(1-t)**self.n)
        beta = self.del_beta*(1-f_t)
        gamma = self.del_gamma*f_t
        return beta, gamma
    def compute_time_derivative_gamma(self,t):
        #f_t = t**self.n/(t**self.n+(1-t)**self.n)
        #h_t = t**self.n+(1-t)**self.n
        n = self.n
        t_n = t**n
        one_minus_t_n = (1 - t)**n
        denominator_sqrt = (t_n + one_minus_t_n)
        
        return n * t**(n-1) / denominator_sqrt - n * t_n * (t**(n-1) + (1-t)**(n-1)) / denominator_sqrt**2

class PiecewiseLinearScheduler(SchedulerStrategy):
    """
    f(t) = -2t^3+3t^2
    the main purpose of this scheduler is imposing to eliminate the Adiabatic term with in time step 0 and 1.
    The H(t) = f(t)H_ising + (1-f(t))H_mixing + df/dt \alpha(t)H_ad
    H_ad disappears only under the condition df/dt(0)=df/dt(1)=0
    """
    def __init__(self):
        pass

    def compute(self, t):
        """Computes y based on the piecewise linear function."""
        if 0 <= t < 0.5:
            gamma = 2*t 
        #elif 0.2 <= t <=8:
        #    gamma = 1
        elif 0.5 <= t <= 1:
            gamma = 2*(1-t)
        beta = 1- gamma
        return beta, gamma
    def compute_time_derivative_gamma(self,t):
        return 0


class QAOAScheduler:
    def __init__(self, strategy: SchedulerStrategy):
        self.strategy = strategy  # Inject strategy

    def compute_gamma(self, t):
        _,gamma = self.strategy.compute(t)
        return gamma

    def compute_beta(self, t):
        beta,_ = self.strategy.compute(t)
        return beta

    def compute_beta_gamma(self,t):
        return self.strategy.compute(t)

    def compute_time_derivative(self, t):
        return self.strategy.compute_time_derivative_gamma(t)
