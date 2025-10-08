# monte_carlo_pricer.py
import numpy as np

class MonteCarloOptionPricer:
    def __init__(self, S, K, T, r, sigma, n_simulations=10000, seed=42):
        """
        Monte Carlo pricer for European options.

        Parameters
        ----------
        S : float
            Initial stock price
        K : float
            Strike price
        T : float
            Time to maturity (in years)
        r : float
            Risk-free interest rate
        sigma : float
            Volatility of underlying asset
        n_simulations : int, optional
            Number of Monte Carlo simulations (default is 10,000)
        seed : int, optional
            Random seed for reproducibility
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.n_simulations = n_simulations
        self.seed = seed  

    def simulate_terminal_price(self):
        """Simulate terminal stock price under Black–Scholes dynamics."""
        if self.seed is not None:
            np.random.seed(self.seed)

        # Generate standard normal samples
        Z = np.random.standard_normal(self.n_simulations)

        # Black–Scholes terminal price formula under risk-neutral measure
        ST = self.S * np.exp(
            (self.r - 0.5 * self.sigma**2) * self.T
            + self.sigma * np.sqrt(self.T) * Z
        )
        return ST
    
    def simulate_paths(self, n_steps=250, n_paths=10):
        """
        Simulate full stock price paths under Black–Scholes dynamics.

        Parameters
        ----------
        n_steps : int
            Number of time steps in each path
        n_paths : int
            Number of independent paths to simulate

        Returns
        -------
        paths : ndarray, shape (n_steps+1, n_paths)
            Simulated stock price paths
        time_grid : ndarray
            Array of time points corresponding to rows of `paths`
        """
        if self.seed is not None:
            np.random.seed(self.seed)

        dt = self.T / n_steps
        time_grid = np.linspace(0, self.T, n_steps + 1)

        # Initialise array
        paths = np.zeros((n_steps + 1, n_paths))
        paths[0] = self.S

        # Simulate
        for t in range(1, n_steps + 1):
            Z = np.random.standard_normal(n_paths)
            paths[t] = paths[t-1] * np.exp(
                (self.r - 0.5 * self.sigma**2) * dt
                + self.sigma * np.sqrt(dt) * Z
            )

        return paths, time_grid

    def price(self, option_type="call"):
        """
        Compute Monte Carlo price of a European option.

        Parameters
        ----------
        option_type : str
            "call" or "put"

        Returns
        -------
        float
            Monte Carlo estimated option price
        """
        ST = self.simulate_terminal_price()

        if option_type == "call":
            payoff = np.maximum(ST - self.K, 0)
        elif option_type == "put":
            payoff = np.maximum(self.K - ST, 0)
        else:
            raise ValueError("option_type must be 'call' or 'put'")

        return np.exp(-self.r * self.T) * np.mean(payoff)
    def price_std(self, option_type="call"):
        """
        Compute the standard error of the Monte Carlo option price estimate.

        Parameters
        ----------
        option_type : str
            "call" or "put"

        Returns
        -------
        float
            Standard error of the Monte Carlo estimated option price
        """
        ST = self.simulate_terminal_price()
        discount = np.exp(-self.r * self.T)

        if option_type == "call":
            payoff = np.maximum(ST - self.K, 0)
        elif option_type == "put":
            payoff = np.maximum(self.K - ST, 0)
        else:
            raise ValueError("option_type must be 'call' or 'put'")

        discounted_payoff = discount * payoff
        return np.std(discounted_payoff, ddof=1) / np.sqrt(self.n_simulations)

    
    