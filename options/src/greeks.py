import numpy as np
from scipy.stats import norm

class greeks:
    def __init__(self, S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call", q: float = 0.0):
        """
        Black–Scholes Greeks for European options.
        S: Spot price
        K: Strike price
        T: Time to maturity (in years)
        r: Risk-free interest rate
        sigma: Volatility
        option_type: "call" or "put"
        q: continuous dividend yield
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.option_type = option_type.lower()
        self.q = q

    def _d1(self):
        return (np.log(self.S / self.K) + (self.r - self.q + 0.5*self.sigma**2) * self.T) / (self.sigma*np.sqrt(self.T))

    def _d2(self):
        return self._d1() - self.sigma*np.sqrt(self.T)

    def delta(self):
        """Black–Scholes Delta with dividend yield q."""
        d1 = self._d1()
        w = np.exp(-self.q * self.T)
        if self.option_type == "call":
            return w * norm.cdf(d1)
        elif self.option_type == "put":
            return w * (norm.cdf(d1) - 1.0)

    def gamma(self):
        """Gamma."""
        d1 = self._d1()
        return np.exp(-self.q * self.T) * norm.pdf(d1) / (self.S * self.sigma * np.sqrt(self.T))

    def vega(self):
        """Vega."""
        d1 = self._d1()
        return self.S * np.exp(-self.q * self.T) * norm.pdf(d1) * np.sqrt(self.T)

    def theta(self):
        """Theta (per year)."""
        d1, d2 = self._d1(), self._d2()
        first = -(self.S * norm.pdf(d1) * self.sigma * np.exp(-self.q*self.T)) / (2*np.sqrt(self.T))
        if self.option_type == "call":
            return first - self.r*self.K*np.exp(-self.r*self.T)*norm.cdf(d2) + self.q*self.S*np.exp(-self.q*self.T)*norm.cdf(d1)
        elif self.option_type == "put":
            return first + self.r*self.K*np.exp(-self.r*self.T)*norm.cdf(-d2) - self.q*self.S*np.exp(-self.q*self.T)*norm.cdf(-d1)

    def rho(self):
        """Rho."""
        d2 = self._d2()
        if self.option_type == "call":
            return self.K*self.T*np.exp(-self.r*self.T)*norm.cdf(d2)
        elif self.option_type == "put":
            return -self.K*self.T*np.exp(-self.r*self.T)*norm.cdf(-d2)

