# Contributors : Juliana Sporrer (juliana.sporrer.18@ucl.ac.uk)
# Dual Masters in Brain and Mind Sciences (UCL, ENS, & Sorbonne Univeristy)
# -------------------------------------------------------------------------
# References:
# Gershman, S.J., 2015. A Unifying Probabilistic View of Associative Learning.
# PLoS Computational Biology 11, 1–20.
# -------------------------------------------------------------------------

import numpy as np
import numpy.matlib
import matplotlib.pyplot as plt

def create_stimuli(onset, duration, trial_length):

    stimuli = np.zeros((trial_length), dtype = int)

    if onset >= 0:
        stimuli[onset:(onset + duration)] = 1
        return stimuli

def construct_stim_matrix(stimuli, trial_length, nb_stimuli):
    '''
    the strucuture of CSC stimuli is briefly detailed in Gershman 2017
    If a stimulus is present for n time steps, it gets n columns. each row represents a single time step'''
    stim_matrix = np.zeros((trial_length,nb_stimuli*10), dtype = int)

    start=0
    finish=1
    for i in range(nb_stimuli):

        stim_matrix[::,start*trial_length:finish*trial_length] = np.diag(stimuli[:,i])

        start += 1
        finish += 1

    return stim_matrix


# -----------------------------------
# Serial overshadowing Simulation
# -----------------------------------

class serial_overshadowing_simulation():
    """ Simulates the recovery from serial compount overshadowing (with second-order extinction)
            First, creates stimuli.
            Second, creates stimulus and reward matrices.
            Third, applies Kalman-TD and standard-TD models.
    """

    def __init__(self, nb_stimuli, nb_trials, trial_length, onset1, onset2, duration, covariance, noise_variance, diffusion_variance, discount_factor, learning_rate):
        self.nb_stimuli = nb_stimuli
        self.nb_trials = nb_trials
        self.trial_length = trial_length
        self.onset1 = onset1
        self.onset2 = onset2
        self.duration = duration
        self.covariance = covariance
        self.noise_variance = noise_variance
        self.diffusion_variance = diffusion_variance
        self.discount_factor = discount_factor
        self.learning_rate = learning_rate

    def initialise_stimuli(self, OVA = True):
        """
        Creates the stimulus presented together (or alone) with second-order stimulus extinction.
        """
        # AX -> +
        stimuli_1 = np.zeros((self.trial_length, self.nb_stimuli),dtype = int)
        stimuli_1[:,0] = create_stimuli(self.onset1, self.duration, self.trial_length)
        stimuli_1[:,1] = create_stimuli(self.onset1, self.duration, self.trial_length)

        # BY -> +
        stimuli_2 = np.zeros((self.trial_length, self.nb_stimuli), dtype = int)
        stimuli_2[:,2] = create_stimuli(self.onset1, self.duration, self.trial_length)
        stimuli_2[:,3] = create_stimuli(self.onset1, self.duration, self.trial_length)

        # A -> - or B -> - depending on OVA argument
        stimuli_3 = np.zeros((self.trial_length, self.nb_stimuli),dtype = int)
        if OVA == True:
            stimuli_3[:,0] = create_stimuli(self.onset1, self.duration, self.trial_length)
        else:
            stimuli_3[:,2] = create_stimuli(self.onset1, self.duration, self.trial_length)

        # Z -> X
        stimuli_4 = np.zeros((self.trial_length, self.nb_stimuli), dtype = int)
        stimuli_4[:,1] = create_stimuli(self.onset1, self.duration, self.trial_length)
        stimuli_4[:,4] = create_stimuli(self.onset2, self.duration, self.trial_length)

        return stimuli_1, stimuli_2, stimuli_3, stimuli_4

    def initialise_stim_matrix(self, stimuli_1, stimuli_2, stimuli_3, stimuli_4):
        """
        Creates the stimulus matrix for each stimulus presented together (or alone) with second-order stimulus extinction.
        """
        # AX -> +
        matrix_stimuli_1 = construct_stim_matrix(stimuli_1, self.trial_length, self.nb_stimuli)

        # BY -> +
        matrix_stimuli_2 = construct_stim_matrix(stimuli_2, self.trial_length, self.nb_stimuli)

        # A -> -
        matrix_stimuli_3 = construct_stim_matrix(stimuli_3, self.trial_length, self.nb_stimuli)

        # Z -> X
        matrix_stimuli_4 = construct_stim_matrix(stimuli_4, self.trial_length, self.nb_stimuli)
        # All the stimuli
        stim_matrix = np.concatenate((np.matlib.repmat( (matrix_stimuli_1), self.nb_trials, 1), np.matlib.repmat( (matrix_stimuli_2), self.nb_trials, 1)))
        stim_matrix = np.concatenate((stim_matrix, np.matlib.repmat( (matrix_stimuli_3), self.nb_trials, 1)))
        stim_matrix = np.concatenate((stim_matrix, np.matlib.repmat( (matrix_stimuli_4), self.nb_trials, 1)))

        return stim_matrix

    def initialise_reward_matrix(self):
        """
        Creates the reward matrix for each stimulus presented together (or alone) with second-order stimulus extinction.
        """
        # A -> X -> +
        reward_stimuli_1 = create_stimuli((self.onset1 + self.duration - 1), 1, self.trial_length)

        # B -> Y -> +
        reward_stimuli_2 = create_stimuli((self.onset1 + self.duration - 1), 1, self.trial_length)

        # A -> -
        reward_stimuli_3 = np.zeros((self.trial_length), dtype = int)

        # Z -> X
        reward_stimuli_4 = np.zeros((self.trial_length), dtype = int)

        # All the stimuli
        n = self.nb_trials
        reward_matrix = np.concatenate([
            np.tile(reward_stimuli_1, n),   # AX+
            np.tile(reward_stimuli_2, n),   # BY+
            np.tile(reward_stimuli_3, n),   # A- (or B-)
            np.tile(reward_stimuli_4, n),   # Z->X
        ])
        return reward_matrix

# -------------------------------------------------------------------------------------------------
# Parameters - Define parameters used to run KTD and TD and second order stim extinction parameters
# -------------------------------------------------------------------------------------------------

covariance = 1
noise_variance = 1
diffusion_variance = 0.01
discount_factor = 0.98
learning_rate = 0.3

#local parameters
num_stimuli = 5
num_trials = 10
trial_length = 10
duration = 4
onset2 = 0
onset1 = 2

a_idx, x_idx, z_idx =  onset1, trial_length + onset1, 4*trial_length  # A@onset, X@onset, Z's first bin


# -----------------------------------
# Kalman TD & Standard TD Model
# -----------------------------------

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

    # track the kalman gain of x
    K_x = np.zeros(N)

    # track the covariance between a and x
    C_ax = np.zeros(N)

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

        # track the things from figure 4
        K_x[i] = K[x_idx]   
        C_ax[i] = C[x_idx, a_idx]
    
    return W, K_x, C_ax

#launching simulation
second_order_extinction = serial_overshadowing_simulation(num_stimuli, num_trials, trial_length, onset1, onset2, duration, covariance, noise_variance, diffusion_variance, discount_factor, learning_rate)

def simulate(sim, ova, TD):
    st = sim.initialise_stimuli(OVA=ova)
    M = np.asarray(sim.initialise_stim_matrix(*st), dtype=float)
    r = np.asarray(sim.initialise_reward_matrix(), dtype=float)
    return ktd_run(M, r, TD, sim.covariance, sim.diffusion_variance,
                   sim.noise_variance, sim.discount_factor, sim.learning_rate)

res = {(ova, TD): simulate(second_order_extinction, ova, TD)
       for ova in (True, False) for TD in (0, 1)}

# ---- Figure 1: bars ----
row = 3*10*trial_length + trial_length + 1          # second time step of Z->X trial 2
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, TD, title in zip(ax, (0, 1), ("Kalman TD", "TD")):
    vals = [res[(True, TD)][0][row, z_idx], res[(False, TD)][0][row, z_idx]]
    a.bar(["OV-A", "OV-B"], vals, color=["#a97dba", "#5b62a5"])
    a.set_ylim(0, 0.025) 
    a.set_ylabel("Value associated with Z") 
    a.set_xlabel("Condition")
    a.set_title(title, fontweight="bold")
plt.tight_layout()
plt.show()

# ---- Figure 2: covariance and gain of the two groups ----
_, KxA, CaxA = res[(True, 0)]
_, KxB, CaxB = res[(False, 0)]
at = lambda v, t0, t1: v[onset1::trial_length][t0:t1]      # value at the onset step of trials t0..t1-1
x = range(1, 11)
fig, ax = plt.subplots(2, 2, figsize=(10, 7))
ax[0,0].plot(x, at(CaxA, 0, 10), "-ok", lw=2, color = "#5b62a5")
ax[0,0].set(ylim=(-1, .1), xlabel="Phase 1 trial number", ylabel="Posterior covariance (AX)")
ax[0,1].plot(x, at(KxA, 0, 10), "-ok", lw=2, color = "#5b62a5")
ax[0,1].set(ylim=(-.1, .1), xlabel="Phase 1 trial number", ylabel="Kalman gain (X)")
ax[1,0].plot(x, at(CaxA, 20, 30), "-ok", lw=2, color = "#5b62a5", label = "OV-A")
ax[1,0].plot(x, at(CaxB, 20, 30), "-o", color = "#5b62a5", mfc = "w", lw = 2, label = "OV-B")
ax[1,0].legend(frameon=False)
ax[1,0].set(ylim=(-1, .1), xlabel="Phase 2 trial number", ylabel="Posterior covariance (AX)")
ax[1,1].plot(x, at(KxA, 20, 30), "-ok", lw=2, color = "#5b62a5", label="OV-A")
ax[1,1].plot(x, at(KxB, 20, 30), "-o", color="#5b62a5", mfc="w", lw=2, label="OV-B")
ax[1,1].set(ylim=(-.1, .1), xlabel="Phase 2 trial number", ylabel="Kalman gain (X)")
ax[1,1].legend(frameon=False)
plt.tight_layout()
plt.show()