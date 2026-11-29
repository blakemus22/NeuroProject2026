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
def Kalman_TD(stim_matrix, reward_matrix, num_stimuli, trial_length, TD, covariance, diffusion_variance, discount_factor, noise_variance, learning_rate):
    '''
    stim_matrix - matrix of stimulus. each row corresponds to a time step
    reward matrix - vector of rewards for each time step
    TD - true or false, indicates if we are using standard TD or kalman TD
    covaraince - initiali covariance of the weights - scalar that is turned into diagonal matrix
    diffusion_variance - aka q, aka process variance, aka tau
    discount_factor - aka gamma, used when weighting long term rewards
    noise_variance - aka measurement noise
    learning_rate - aka alpha
    '''
    
    
    matrix_num_rows = np.size(stim_matrix,0)  # total number of time steps
    
    # create current weights and weights matrix
    weights = np.zeros(num_stimuli)
    weights_matrix = np.zeros((matrix_num_rows, num_stimuli))
    ax_cov = np.zeros(matrix_num_rows)
    x_kalman = np.zeros(matrix_num_rows)

    # turn covariance and diffusion into matrices
    covariance = covariance*np.eye(num_stimuli)
    diffusion_variance = diffusion_variance*np.eye(num_stimuli)

    for i in range(matrix_num_rows-1):
        w_cur = weights_matrix[i, :]

        # h_t 
        h = stim_matrix[i,:] - discount_factor*stim_matrix[i+1,:]

        # reward and prediction error (scalar)
        rhat = np.dot(h, w_cur)
        prediction_error = reward_matrix[i] - rhat

        # Update covariance matrix (matrix)
        covariance = covariance + diffusion_variance

        # Residual covariance (scalar)
        residual_covariance = h @ covariance @ h + noise_variance

        # Kalman gain (row vector)
        kalman_gain = (covariance @ h) / residual_covariance

        # update kalman gain of x and a-x covariance:
        if TD == 0:
                x_kalman[i] = kalman_gain[1]
                ax_cov[i] = covariance[1,0]
        # Update covariance (matrix)
        covariance = covariance - np.outer(kalman_gain, h) @ covariance
    
        # keep track of 
        # standard td
        if TD == 1:
            weights_matrix[i+1, :] = w_cur + learning_rate*h*prediction_error
        # kalman td
        else:
            weights_matrix[i+1, :] = w_cur + kalman_gain*prediction_error

    if TD == 1:
        return weights_matrix
    else: 
        return weights_matrix, x_kalman, ax_cov

