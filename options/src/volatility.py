import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime

import black_scholes

class DataFetcher:
    def __init__(self, ticker):
        self.ticker = ticker
        self.stock = yf.Ticker(ticker)

    def get_option_data(self, expiry):
        """Fetch option chain for given expiry."""
        opt_chain = self.stock.option_chain(expiry)
        calls = opt_chain.calls
        return calls[['strike', 'lastPrice']]

    def get_spot_price(self):
        """Get latest spot price of the underlying."""
        return self.stock.history(period="1d")['Close'].iloc[-1]


class ImpliedVolCalculator:
    def __init__(self, S, r, expiry):
        self.S = S
        self.r = r
        self.expiry = expiry
        self.T = self._time_to_maturity(expiry)

    def _time_to_maturity(self, expiry):
        """Compute time to expiry in years."""
        expiry_date = datetime.strptime(expiry, "%Y-%m-%d")
        today = datetime.today()
        dt = (expiry_date - today).days
        return max(dt, 1) / 365.0

    def call_iv(self, market_price, K):
        """Invert BS formula to compute implied vol."""
        try:
            iv = brentq(
                lambda sigma: black_scholes.black_scholes(self.S, K, self.T, self.r, sigma) - market_price,
                1e-6, 5.0
            )
            return iv
        except ValueError:
            return np.nan
    

class IVSurface:
    def __init__(self, S: float, r: float, option_type: str = "call"):
        self.S = S
        self.r = r
        self.option_type = option_type

    def implied_volatility(
        self,
        price: float,
        K: float,
        T: float,
        tol: float = 1e-6,
        max_iterations: int = 100
    ) -> float:
        """Compute implied volatility using Brent's method with stability guards."""
        if price <= 0 or T <= 0:
            return np.nan

        # Intrinsic and upper bounds
        intrinsic = max(0.0, self.S - K if self.option_type == "call" else K - self.S)
        max_price = self.S if self.option_type == "call" else K * np.exp(-self.r * T)

        if price <= intrinsic + 1e-8 or price >= max_price - 1e-8:
            return np.nan

        def objective(sigma):
            return black_scholes.black_scholes(self.S, K, T, self.r, sigma, self.option_type) - price

        try:
            return brentq(objective, 1e-9, 10.0, xtol=tol, maxiter=max_iterations)
        except ValueError:
            return np.nan

    def build_surface(self, prices: np.ndarray, strikes: np.ndarray, maturities: np.ndarray) -> np.ndarray:
        """Build implied volatility surface (strike × maturity grid)."""
        nT, nK = len(maturities), len(strikes)
        surface = np.full((nT, nK), np.nan)

        for i, T in enumerate(maturities):
            for j, K in enumerate(strikes):
                surface[i, j] = self.implied_volatility(prices[i, j], K, T)

        return surface

    def moneyness_grid(self, strikes: np.ndarray, maturities: np.ndarray, kind: str = "K_over_F") -> np.ndarray:
        """
        Compute a moneyness grid aligned with an IV surface.
        kind : {"K_over_F", "K_over_S", "log"}
        """
        strikes = np.asarray(strikes)
        maturities = np.asarray(maturities)
        Kmesh, Tmesh = np.meshgrid(strikes, maturities)

        if kind == "K_over_S":
            return Kmesh / self.S
        elif kind == "K_over_F":
            F = self.S * np.exp(self.r * maturities)
            return Kmesh / F[:, None]
        elif kind == "log":
            return np.log(self.S / Kmesh)
        else:
            raise ValueError("kind must be one of {'K_over_F','K_over_S','log'}")
