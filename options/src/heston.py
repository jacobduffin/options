import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import FuncFormatter
from scipy.optimize import brentq
import black_scholes


class HestonParams:
    def __init__(self, kappa, theta, xi, rho, v0, r):
        self.kappa = kappa
        self.theta = theta
        self.xi = xi
        self.rho = rho
        self.v0 = v0
        self.r = r



class HestonModel:
    def __init__(self, params, S0, seed=None):
        self.p = params
        self.S0 = S0
        self.rng = np.random.default_rng(seed)

    def simulate_paths(self, T, n_steps, n_paths):
        """Simulate price and variance paths under Heston dynamics."""
        kappa, theta, xi, rho, v0, r = (
            self.p.kappa, self.p.theta, self.p.xi,
            self.p.rho, self.p.v0, self.p.r
        )

        dt = T / n_steps
        S = np.empty((n_paths, n_steps + 1))
        v = np.empty((n_paths, n_steps + 1))
        S[:, 0] = self.S0
        v[:, 0] = v0

        for t in range(n_steps):
            Z2 = self.rng.standard_normal(n_paths)
            Z1 = rho * Z2 + np.sqrt(1 - rho**2) * self.rng.standard_normal(n_paths)

            v_t = np.maximum(v[:, t], 0.0)
            v[:, t + 1] = v_t + kappa * (theta - v_t) * dt + xi * np.sqrt(v_t * dt) * Z2
            v[:, t + 1] = np.maximum(v[:, t + 1], 0.0)

            S[:, t + 1] = S[:, t] * np.exp(
                (r - 0.5 * v_t) * dt + np.sqrt(v_t * dt) * Z1
            )

        return S, v

    #  Monte Carlo European call pricing
    def price_call_mc(self, K, T, n_paths=20000, n_steps=252):
        """Monte Carlo estimate of European call price."""
        r = self.p.r
        S, _ = self.simulate_paths(T, n_steps, n_paths)
        ST = S[:, -1]
        payoff = np.maximum(ST - K, 0)
        return np.exp(-r * T) * np.mean(payoff)

    # Black–Scholes implied volatility
    def implied_vol(self, price, K, T, tol=1e-6):
        """Invert BS formula to find implied volatility."""
        S0, r = self.S0, self.p.r
        intrinsic = max(S0 - K * np.exp(-r * T), 0.0)
        if price <= intrinsic + 1e-6:
            return np.nan

        def objective(sigma):
            return black_scholes.black_scholes(S0, K, T, r, sigma, option="call") - price

        try:
            return brentq(objective, 1e-4, 3.0, xtol=tol)
        except ValueError:
            return np.nan

    
    # Compute Implied Volatility Surface
    def compute_vol_surface(self, K_values, T_values, n_paths=20000, n_steps_per_year=252):
        """Compute σ_impl(K, T) grid via Monte Carlo simulation."""
        IV = np.full((len(T_values), len(K_values)), np.nan)

        for i, T in enumerate(T_values):
            for j, K in enumerate(K_values):
                price = self.price_call_mc(K, T, n_paths, int(n_steps_per_year * T))
                IV[i, j] = self.implied_vol(price, K, T)

        mean_val = np.nanmean(IV)
        IV = np.nan_to_num(IV, nan=mean_val)
        return IV

    # Plot the 3D Volatility Surface
    def plot_vol_surface(self, K_values, T_values, IV):
        """3D plot of the implied volatility surface."""
        K_grid, T_grid = np.meshgrid(K_values, T_values)
        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111, projection="3d")

        surf = ax.plot_surface(
            K_grid, T_grid, IV,
            cmap="viridis", edgecolor="k", linewidth=0.3, alpha=0.9
        )

        cbar = fig.colorbar(surf, shrink=0.6, aspect=10, pad=0.1)
        cbar.set_label("Implied Volatility", fontsize=12)

        ax.set_xlabel("Strike K", fontsize=12)
        ax.set_ylabel("Maturity T (years)", fontsize=12)
        ax.set_zlabel("Implied Vol (%)", fontsize=12)
        ax.zaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{100*x:.1f}%"))
        ax.view_init(elev=25, azim=-45)
        plt.title("Heston Monte Carlo Implied Volatility Surface", fontsize=14, fontweight="bold")
        plt.show()
