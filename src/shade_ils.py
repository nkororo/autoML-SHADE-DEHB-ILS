import numpy as np
from dehb import DEHB
from scipy.stats import cauchy
from scipy.optimize import fmin_l_bfgs_b


class SHADE_DEHB_ILS(DEHB):
    # CONSTRUCTOR
    def __init__(self, *args, memory_size=10, **kwargs):
        # Call the constructor of the parent DEHB class to initialize base attributes
        super().__init__(*args, **kwargs)

        # --- SHADE Specific Configurations---
        self.H = memory_size  # Historical memory size
        self.memory_cr = np.full(self.H, 0.5)  # Success memory for the Crossover Rare
        self.memory_f = np.full(self.H, 0.5)   # Success memory for the Scaling Factor
        self.k = 0  # Counter for the circular memory update
        self.archive, self.s_cr, self.s_f, self.s_delta_f = [], [], [], []  # Lists for external archive, successful Cr, F and improvment values
        self._active_params = {}  # Tracking parameters uses for each configuration

        # --- ILS (Iterated Local Search) Configurations ---
        self.methods = ['mts', 'grad']  # Local search heuristics
        self.method_improvements = {m: 0.0 for m in self.methods}  # Tracking effectiveness of each method
        self.current_method = 'mts'  # Initial local search method
        self.stagnation_counter = 0  # Counter to track rounds without improvement in the incumbent
        self.ls_threshold = 0.05  # Minimal improvement threshold

    def _get_params_from_history(self):
        """
        Generate F and  Cr values based on historical success memory.
        Use a Cauchy distribution for F and Normal distribution for Cr.
         """
        r = np.random.randint(0, self.H)  # Select a random index from memory

        # Generate Cr using Normal distribution
        cr = np.random.normal(self.memory_cr[r], 0.1)
        cr = np.clip(cr, 0, 1)

        # Generate F using Cauchy distribution
        f = -1
        while f <= 0:
            f = cauchy.rvs(loc=self.memory_f[r], scale=0.1)
            if f > 1.0:
                f = 1.0  # Truncate F to 1.0 if it exceeds the limit

        # Variable p-best rate for the mutation strategy
        p = np.random.uniform(0.05, 0.2)

        return f, cr, p

    def _apply_local_search(self, x0, fitness_fun, method, max_evals, fidelity=None):
        """
        Executes intensive local optimisation (L-BFGS-B and MTS).
        All search vectors are normalized within the [0, 1] range.
        """
        lower_val = 0.0
        upper_val = 1.0
        # Search boundaries in the vectorized space
        bounds = [(lower_val, upper_val)] * self.dimensions

        if method == 'grad':
            try:
                # Quasi-Newton method (L-BFGS-B) for continuous parameter refinement
                res = fmin_l_bfgs_b(fitness_fun, x0=x0, approx_grad=True,
                                    bounds=bounds, maxfun=max_evals, disp=False)
                return res[0], res[1], res[2]['funcalls']
            except Exception:
                return x0, fitness_fun(x0), 0

        elif method == 'mts':
            # Multiple Trajectory Search (MTS-LS1) - Local search focused on coordinate descent
            best_x = x0.copy()
            best_f = fitness_fun(x0)
            sr = (upper_val - lower_val) * 0.2   # Initial search range

            # Iterate through each dimension (hyperparameter) up to the evaluation limit
            for i in range(min(self.dimensions, max_evals)):
                old_val = best_x[i]
                for direction in [-1, 1]:
                    # Perturb the current coordinate by the search range (sr)
                    # np.clip ensures the new value stays within the [0, 1] normalized bounds
                    best_x[i] = np.clip(old_val + direction * sr, lower_val, upper_val)
                    new_f = fitness_fun(best_x)  # Evaluate the new configuration

                    # Greedy Improvement Check
                    if new_f < best_f:
                        best_f = new_f
                        sr *= 1.1  # # Success factor: Expand the search range for the next step
                        break
                    else:
                        best_x[i] = old_val  # Revert to the original value
                        sr *= 0.5  # Contraction factor: Shrink the search range to be more precise
            return best_x, best_f, max_evals

    def _update_history(self):
        """
        Updates the historical memory using succes-weighted means.
        This allows the algorithm to adapt to the fitness landscape dynamically.
        """
        # Check if successful parameters were recorded
        if len(self.s_cr) == 0:
            return

        # Calculate the weights based on fitness improvement (Delta fitness)
        sum_delta_f = np.sum(self.s_delta_f)
        if sum_delta_f == 0:
            # Case of no improvement: use uniform weights
            weights = np.ones(len(self.s_delta_f)) / len(self.s_delta_f)
        else:
            # Assign higher weights to parameters that yielded larger improvements
            weights = np.array(self.s_delta_f) / sum_delta_f

        # Update Crossover Rate Memory using Weighted Aritmetic Mean
        self.memory_cr[self.k] = np.sum(weights * np.array(self.s_cr))

        # Update Scaling Factor Memory using Lehmer Mean
        num_f = np.sum(weights * (np.array(self.s_f) ** 2))
        den_f = np.sum(weights * np.array(self.s_f))
        self.memory_f[self.k] = num_f / den_f

        # Ensures to overwrite the oldest entry in the fixed-size memory
        self.k = (self.k + 1) % self.H

        # Clear the temporary buffers to start a new learning period
        self.s_cr, self.s_f, self.s_delta_f = [], [], []

    def ask(self, n_configs=1):
        """
        Generated new candidates configurations by integrating SHADE logic
        into the DEHB sampling process.
        """

        # Sample F, Cr and p  from historical success memory
        f_shade, cr_shade, p_shade = self._get_params_from_history()

        # Inject SHADE parameters into each DE engine
        for fidelity in self.de:
            self.de[fidelity].mutation_factor = f_shade
            self.de[fidelity].crossover_prob = cr_shade
            self.de[fidelity].mutation_strategy = 'currenttobest1'
            self.de[fidelity].p = p_shade
            # Provide the external archive to the DE engine to maintain diversity
            self.de[fidelity].archive = np.array(self.archive) if len(self.archive) > 0 else None

        # Call parent DEHB ask() to perform the actual sampling with updated parameters
        job_info = super().ask(n_configs=n_configs)

        if isinstance(job_info, dict):
            self._active_params[job_info['config_id']] = (f_shade, cr_shade)
        else:
            for job in job_info:
                self._active_params[job['config_id']] = (f_shade, cr_shade)

        return job_info

    def tell(self, job_info: dict, result: dict, replay: bool = False) -> None:
        """
        Processes the evaluation result, updates SHADE memory,
        and triggers Iterated Local Search (ILS) upon stagnation.
        """
        config_id = job_info["config_id"]
        fidelity = job_info["fidelity"]
        parent_id = job_info["parent_id"]

        # Parse fitness from the result dictionary
        if isinstance(result, dict):
            fitness = float(result["fitness"])
        else:
            fitness = float(result)

        de_engine = self.de[fidelity]

        # Retrieve parent fitness to calculate improvement (delta fitness)
        try:
            parent_fitness = de_engine.fitness[parent_id]
        except (IndexError, AttributeError):
            parent_fitness = np.inf

        # --- SHADE Logic ---
        if fitness <= parent_fitness:
            # Check if the new trial is better, record the parameters that led to success
            if config_id in self._active_params:
                f_used, cr_used = self._active_params.pop(config_id)
                delta_f = max(1e-9, abs(parent_fitness - fitness)) if parent_fitness != np.inf else 0.1
                self.s_f.append(f_used)
                self.s_cr.append(cr_used)
                self.s_delta_f.append(delta_f)

            # Add the replaced parent to the archive to preserve genetic diversity
            try:
                parent_vector = de_engine.population[parent_id].copy()
                self.archive.append(parent_vector)
                # Keep archive size within the population limit
                if len(self.archive) > de_engine.population.shape[0]:
                    self.archive.pop(np.random.randint(0, len(self.archive)))
            except (IndexError, AttributeError):
                pass

        # --- UPDATE DEHB INCUMBENT ---
        previous_inc_score = self.inc_score
        super().tell(job_info, result, replay=replay)

        # --- STAGNATION DETECTION (ILS Trigger) ---
        if self.inc_score < previous_inc_score:
            # Performance Tracking of the local search method
            if np.isfinite(previous_inc_score) and previous_inc_score != 0:
                improvement_ratio = (previous_inc_score - self.inc_score) / abs(previous_inc_score)
            else:
                improvement_ratio = 0.1

            if hasattr(self, 'method_improvements'):
                self.method_improvements[self.current_method] = improvement_ratio

            # Improvement found: Reset stagnation counter
            self.stagnation_counter = 0
        else:
            # No improvement: Increment stagnation counter
            self.stagnation_counter += 1

        # --- ILS TRIGGER---
        # If the incumbent has not improved for 3 rounds, start intensive refinement
        # ILS is triggered only on a probability of 20% and np.random.rand() < 0.2
        if self.stagnation_counter >= 3 and self.inc_config is not None:
            method = getattr(self, 'current_method', 'mts')
            max_fidelity = self.fidelities[-1]  # Always refine on the highest budget

            # # Wrapper function to convert search vectors back to fitness scores
            def wrap_fit(vec):
                config = self.vector_to_configspace(vec)
                res = self.f(config, max_fidelity)
                return float(res["fitness"]) if isinstance(res, dict) else float(res)

            # Execute Local Search (MTS-LS1 or L-BFGS-B) on the current incumbent
            refined_vec, refined_f, _ = self._apply_local_search(
                x0=self.inc_config,
                fitness_fun=wrap_fit,
                method=method,
                max_evals=10,
                fidelity=fidelity
            )

            # Update incumbent only if local search found a better point
            if refined_f < self.inc_score:
                print(f"  [ILS SUCCESS] {method.upper()} optimized incumbent: {self.inc_score:.4e} -> {refined_f:.4e}")
                self.inc_score = refined_f
                self.inc_config = refined_vec
                self.stagnation_counter = 0

        # Update historical memory (M_F, M_Cr) once enough success data is collected
        if len(self.s_f) >= self.H:
            self._update_history()
