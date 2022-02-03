import matplotlib.pyplot as plt
import numpy as np

def takagi(x, N, gamma=1/np.sqrt(2)):
    '''
    takagi function up to N

    T(x) = sum_{n=0}^N gamma^n f(2^n x)

    with

    f(x) = d_Z(x)

    where d_Z is the distance from the nearest integer
    Args:
        x: point in R or set of points in R^d
        gamma: model parameter
        N: number up to which we sum

    Returns: evaluation of takagi function up to N in R or R^d depending on input
    '''

    x = np.array(x, dtype=float)
    
    T = np.zeros(x.shape)
    
    for n in range(N):
        f_input = np.power(2,n) * x  
        f_x = np.abs(np.round(f_input) - f_input)
        
        T += np.power(gamma,n) * f_x
        
    return T

def cosinusoidal(x, N, gamma=1/np.sqrt(2)):
    '''
    cosinusoidal function up to N

    T(x) = sum_{n=0}^N gamma^n f(2^n x)

    with

    f(x) = cos(x)

    Args:
        x: point in R or set of points in R^d
        gamma: model parameter
        N: number up to which we sum

    Returns: evaluation of cosinusoidal function up to N in R or R^d depending on input
    '''

    x = np.array(x, dtype=float)
    
    T = np.zeros(x.shape)
    
    for n in range(N):
        f_input = 2*np.pi * np.power(2,n) * x  
        f_x = np.cos(f_input)
        
        T += np.power(gamma,n) * f_x
        
    return T


x = np.linspace(0,1,10000, dtype=float)

# evaluate both
T_x = takagi(x, 100000)
W_x = cosinusoidal(x,100000)



## Plot Takagi
fig, ax = plt.subplots()

ax.plot(x, T_x, linewidth=1)
ax.set_xlabel('x', loc='right')
ax.set_ylabel('T(x)', rotation=0, loc='top')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()

plt.savefig('takagi_function.png', dpi=300)
plt.show()






## Plot cosinusoidal
fig, ax = plt.subplots()

ax.plot(x, W_x, linewidth=1)
ax.set_xlabel('x', loc='right')
ax.set_ylabel('W(x)',rotation=0, loc='top')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.yaxis.tick_left()
ax.spines['bottom'].set_position('zero')
plt.tight_layout()

plt.savefig('W_x_function.png', dpi=300)
plt.show()