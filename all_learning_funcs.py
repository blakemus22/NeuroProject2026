import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import numpy.matlib

## this is the TRIAL LEVEL kalman filter model
## each trial has a vector of stimuli and a reward, and the associative weights are updated using the Kalman gain
## uncertainty is tracked in a covariance matrix
## returns a list of dictionaries

def kalman_filter(X, r, c=1.0, s=1.0, q=0.0):
    """
    X  : (N, D) array of stimulus/feature vectors, one row per trial
    r  : (N,) array of rewards
    c  : prior variance of the weights (prior covariance = c * I)
    s  : reward noise variance (scalar or length-N array) - measurement noise
    q  : transition (diffusion) variance (scalar or length-N array) - process noise
    N trials, D stimuli
    """
    X = np.asarray(X, dtype=float)
    r = np.asarray(r, dtype=float).ravel()
    N, D = X.shape

    # initialize weight vector and initial covariance
    w = np.zeros((D, 1))
    C = c * np.eye(D)
    I = np.eye(D)

    # broadcast scalars to length-N arrays
    s = s * np.ones(N)
    q = q * np.ones(N)

    model = []
    for n in range(N):
        # calculate predicted reward
        x_n = X[n, :].reshape(1, D)            # row vector, 1 x D
        rhat = (x_n @ w).item()  

        # calculate prediction error       
        dt = r[n] - rhat     

        # update covariance, calculate                
        C = C + q[n] * I                     # a priori covariance
        P = (x_n @ C @ x_n.T).item() + s[n]    
        K = (C @ x_n.T) / P                    # Kalman gain, D x 1
        w0 = w.copy()


        w = w + K * dt                  

        # update covariance matrix based on data
        C = C - K @ x_n @ C                   

        # model is a list of dictionaries, where model[n] corresponds to the n-th trial
        model.append({"w0": w0.ravel(), "C": C.copy(), "K": K.ravel(),
                      "dt": dt, "rhat": rhat})

    return model


# creates stimuli for a single trial. could just do this manually, but Gershman used this
def create_stimuli(onset, duration, trial_length):

    stimuli = np.zeros((trial_length), dtype = int)

    if onset >= 0:
        stimuli[onset:(onset + duration)] = 1
        return stimuli

def construct_stim_matrix(stimuli, num_trials):

    stim_matrix = np.matlib.repmat(stimuli, num_trials, 1)

    return stim_matrix


## The Kalman TD and standard TD model, which is controlled by the 'TD' argument
## Under standard TD, weights are updated via a learning rate, and no uncertainty is tracked
## Under Kalman TD, weights are updated at each time step with the Kalman gain, and uncertainty is tracked in covariance matrix

## we could return a ton of things out of this function. Adjust the return values to be what you need

## stimuli are inputtied in the complete serial compound (CSC) representation
## each row represents a time step. each column represents a STIMULI and within trial timestep, each entry = 1(stimuli at that time step is on) or 0
## ex: 5 stimuli, 10 time steps per trial, 10 trials = 100 rows, 50 columns
def ktd_run(stim_mat, reward, TD, c, tau, s, gamma, lr):
    '''
    F - stimulus matrix - uses csc implementation, so there are 50 columns(one for each stimuli for each time step) and 400 rows
    reward - reward - array of rewards for each trial
    TD - true(1) or false(0), indicating whether we are using standard TD(1) or KTD(0)
    c - initial diagonal values for covariance - its probably 1
    tau - process noise - diffusion of weights after every time step
    s - reward noise, equivalent to sigma_r in Gershman 2017
    gamma - discount rate
    lr - under standard TD, this is the learning rate.
    '''
    # initialize weights and covariance
    N, D = stim_mat.shape
    w = np.zeros(D)
    C = c*np.eye(D)
    W = np.zeros((N, D))

    for i in range(N-1):
        # calculate prediction error from discounted reward
        h = stim_mat[i] - gamma*stim_mat[i+1]
        d = reward[i] - h @ w

        # update covariance matrix, calculate kalman gain
        C = C + tau*np.eye(D)
        K = C @ h / (h @ C @ h + s)
        C = C - np.outer(K, h) @ C

        # update weights
        if TD == 1:
            w = w + lr*h*d
        else: 
            w = w + K*d
        W[i+1] = w

    return W

