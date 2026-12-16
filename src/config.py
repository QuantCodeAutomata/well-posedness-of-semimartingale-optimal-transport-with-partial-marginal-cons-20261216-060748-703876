"""All experiment parameters (module-level variables).

The paper (Chassagneux, Crepey, Loeper, Ruelland) is theoretical and gives no numerical
example; every numerical value below is a choice of this replication unless a comment cites
a paper section. "not specified in the paper" means the paper leaves the value open.
"""

# ---------------------------------------------------------------- common model setup
DIMENSION = 1  # state dimension d; log-price coordinate (Remark 3.3, Section 3.3)
X0 = 0.0  # initial log-price x0, mu_0 = delta_{x0} (Sections 3.2-3.3); not specified in the paper
MATURITIES = (0.5, 1.0)  # tau_1..tau_P in years, tau_P = T; not specified in the paper
STRIKES = (0.9, 1.0, 1.1)  # put strikes K_{i(p,m)} (distinct, positive, Remark 3.3), same at every maturity; not specified in the paper
SIGMA_REF = (0.25, 0.35)  # piecewise-constant Black-Scholes vol on each maturity interval for the reference prices; not specified in the paper
SEED = 12345  # random seed for all Monte Carlo steps

# ---------------------------------------------------------------- numerical scheme
GRID_HALF_WIDTH = 4.0  # R: truncation of the state domain [-R, R]; not specified in the paper
GRID_POINTS = 401  # spatial nodes (odd so that x0 = 0 is a node); notes suggest 200-500
STEPS_PER_INTERVAL = 100  # implicit time steps on each (tau_{p-1}, tau_p); notes suggest 100
NEWTON_TOL = 1e-13  # sup-norm tolerance of the Newton iteration of every implicit step
NEWTON_MAX_ITER = 30  # maximal Newton iterations per implicit step

# ---------------------------------------------------------------- running costs / Hamiltonians
BETA_MIN = 0.01  # kappa: lower bound of beta = sigma^2 (uniform ellipticity, Assumption 6(i))
BETA_MAX = 0.36  # C: upper bound of beta (D1 of Assumption 3)
BETA_CENTER = 0.04  # beta = h'(0): variance selected by lambda = 0 (smooth log-martingale cost)
H_SMOOTHING = 1.0  # s: length scale of the logistic profile of h' (smooth convex h, Remark 3.3)
BOX_ALPHA_BOUND = 0.3  # bound |alpha| <= C in dom F of the box-quadratic cost (D1)
BOX_ALPHA_REF = -0.02  # alpha_0 of F = (1/2)|alpha-alpha_0|^2 + (1/2)|beta-beta_0|^2 (Section 2 example)
BOX_BETA_REF = 0.04  # beta_0 of the box-quadratic cost

# ---------------------------------------------------------------- dual optimisation (exp 3, 5, 7)
DUAL_GTOL = 1e-12  # L-BFGS-B projected-gradient tolerance
DUAL_MAX_ITER = 500  # L-BFGS-B iteration cap
NEWTON_POLISH_TOL = 1e-11  # target sup-norm of grad Phi_0 - pi after Newton polishing
HESSIAN_FD_STEP = 1e-5  # central difference step for Hess Phi_0 from the exact gradient

# ---------------------------------------------------------------- exp 1: Markovian projection / Fokker-Planck
EXP1_PATHS = 200_000  # Monte Carlo paths of the path-dependent law P
EXP1_STEPS = 200  # Euler-Maruyama steps on [0, T]
EXP1_BINS = 60  # bins of the conditional-expectation estimator E[alpha_t | X_t = x]
EXP1_BETA_BASE = 0.09  # beta_t = base + amp * tanh(running mean of X): path-dependent variance
EXP1_BETA_AMP = 0.08  # amplitude of the path dependence of beta_t
EXP1_ALPHA_SCALE = 0.5  # alpha_t = -scale * beta_t + drift from the running max (non-martingale drift)
EXP1_DRIFT_RUNMAX = -0.3  # coefficient of the running maximum in alpha_t
EXP1_TEST_FUNCTIONS = 3  # number of smooth test functions of the weak Fokker-Planck check

# ---------------------------------------------------------------- exp 2: duality
EXP2_RANDOM_LAMBDAS = 200  # random multipliers for the weak-duality check
EXP2_LAMBDA_SCALE = 5.0  # std of the Gaussian random multipliers
EXP2_CVX_GRID_HALF_WIDTH = 3.0  # R of the coarse grid of the convex primal program
EXP2_CVX_GRID_POINTS = 61  # nodes of the coarse grid of the convex primal program
EXP2_CVX_STEPS_PER_INTERVAL = 15  # steps per interval of the convex primal program
EXP2_LEMMA2_POINTS = 2000  # random points for the continuity check of H (Lemma 2)

# ---------------------------------------------------------------- exp 3: HJB cascade
EXP3_REG_EPS = (1e-1, 1e-2, 1e-3, 1e-4)  # eps of the regular sub-solutions u_p = phi_p + eps (T - t + P - p + 1)
EXP3_CONVEXITY_TRIPLES = 200  # random (lambda_1, lambda_2, theta) triples for the convexity check
EXP3_START_POINTS = 4  # number of different dual starting points for attainment

# ---------------------------------------------------------------- exp 4: uniqueness
EXP4_PATHS = 100_000  # Monte Carlo paths of the feedback SDE
EXP4_STEPS_LIST = (25, 50, 100, 200, 400)  # time steps for the pathwise-uniqueness refinement study
EXP4_PERTURBED_STARTS = 4  # dual starting points / solver initialisations used for the uniqueness check
EXP4_COUPLING_PATHS = 20_000  # paths of the strong-error (common Brownian motion) refinement study
EXP4_FD_STEP = 1e-5  # central difference step for the gradient formula check

# ---------------------------------------------------------------- exp 5: strong convexity
EXP5_RADIUS = 3.0  # radius of the ball of multipliers sampled for local strong convexity
EXP5_SAMPLES = 60  # random multipliers / triples
EXP5_PRICE_DIRS = 12  # price perturbation directions for the Lipschitz study
EXP5_PRICE_RADII = (0.0005, 0.001, 0.002, 0.004)  # price perturbation sizes |h|; larger perturbations leave the admissible set for the bounded-beta costs

# ---------------------------------------------------------------- exp 6: AW_2 continuity
EXP6_PATHS = 40_000  # Monte Carlo paths of the coupled SDEs
EXP6_STEPS = 400  # Euler steps on [0, T] for the coupled SDEs
EXP6_PRICE_SCALES = (0.004, 0.002, 0.001, 0.0005, 0.00025)  # |pi_n - pi| along the sequence; kept small so pi_n stays in int(P) for the bounded-beta costs
EXP6_DIRECTION_SEED = 7  # seed of the direction pi_n = pi + scale * direction

# ---------------------------------------------------------------- exp 7: calibration
EXP7_PATHS = 400_000  # Monte Carlo paths for the reconstructed law
EXP7_STEPS = 400  # Euler steps for the reconstructed law
EXP7_HESTON_PATHS = 400_000  # Monte Carlo paths for the Heston target prices
EXP7_HESTON_STEPS = 200  # Euler steps per maturity interval for the Heston target prices
EXP7_PRICE_TOL = 1e-9  # tolerance on sup|grad Phi_0(lambda*) - pi|

# Heston reference model for target prices (Section 3.1 leaves the reference model open)
HESTON_KAPPA = 2.0  # mean reversion speed of the variance; not specified in the paper
HESTON_THETA = 0.09  # long-run variance; not specified in the paper
HESTON_XI = 0.3  # volatility of variance; not specified in the paper
HESTON_RHO = -0.5  # spot/variance correlation; not specified in the paper
HESTON_V0 = 0.08  # initial variance; not specified in the paper

# ---------------------------------------------------------------- exp 8: valuation stability / hedging
EXP8_PATHS = 40_000  # Monte Carlo paths
EXP8_STEPS = 400  # Euler steps
EXP8_EXTRA_STRIKES = (0.8, 0.85, 0.95, 1.05, 1.15, 1.2)  # non-calibration put strikes
EXP8_EXTRA_TIMES = (0.25, 0.75)  # non-calibration maturities
EXP8_PRICE_SCALES = (0.004, 0.002, 0.001, 0.0005, 0.00025)  # |pi_n - pi| along the sequence pi_n -> pi in int(P)
EXP8_HEDGE_STRIKE = 1.0  # strike K of the hedged put G = (K - e^{X_T})^+; its log-coordinate Lipschitz constant is L = K
EXP8_HEDGE_CAP = 3.0  # k: bound |theta_t| <= k on the hedging strategy
EXP8_HEDGE_CAPITAL_SHIFT = 0.0  # extra initial capital added to the model price m
