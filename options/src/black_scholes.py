# black_scholes.py
import numpy as np
import scipy.stats as si

def black_scholes(S, K, T, r, sigma, option="call"):
    """
    Black-Scholes option pricing model.

    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free interest rate (annual, continuous compounding)
    sigma : float
        Volatility of the underlying asset (annual standard deviation)
    option : str
        "call" for call option, "put" for put option

    Returns
    -------
    float
        Option price
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option.lower() == "call":
        price = (S * si.norm.cdf(d1, 0.0, 1.0) -
                 K * np.exp(-r * T) * si.norm.cdf(d2, 0.0, 1.0))
    elif option.lower() == "put":
        price = (K * np.exp(-r * T) * si.norm.cdf(-d2, 0.0, 1.0) -
                 S * si.norm.cdf(-d1, 0.0, 1.0))
    else:
        raise ValueError("Option type must be 'call' or 'put'")

    return price


if __name__ == "__main__":
    # Example usage
    S = 100     # Current stock price
    K = 100     # Strike price
    T = 1.0     # Time to maturity in years
    r = 0.05    # Risk-free rate (5%)
    sigma = 0.2 # Volatility (20%)

    call_price = black_scholes(S, K, T, r, sigma, option="call")
    put_price = black_scholes(S, K, T, r, sigma, option="put")

    print(f"European Call Option Price: {call_price:.4f}")
    print(f"European Put Option Price:  {put_price:.4f}")
