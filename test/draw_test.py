import matplotlib.pyplot as plt
import numpy as np
if __name__=="__main__":
    x = np.linspace(0,1,20)
    y = [30*t**4-60*t**3+30*t**2 for t in x]
    y1 = [0.5*np.exp(-3 * (1 - t) ) for t in x]
    y2 = [0.5*3*np.exp(-3*(1-t)) for t in x]
    #plt.plot(x,y)
    plt.plot(x,y1)
    plt.plot(x,y2)
    plt.show()
