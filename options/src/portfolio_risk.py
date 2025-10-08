import math 
import numpy as np
import pandas as pd 
import black_scholes 
from src.greeks import greeks
import matplotlib.pyplot as plt


class Risk:
    def __init__(self, portfolio: pd.DataFrame, S: float, r: float, sigma: float, q: float = 0.0):
        """
        portfolio : DataFrame with columns ['kind', 'K', 'T', 'qty']
        S         : current spot price
        r         : risk-free rate
        sigma     : volatility
        q         : dividend yield (default 0)
        """
        self.portfolio = portfolio
        self.S = S
        self.r = r
        self.q = q
        self.sigma = sigma

    def agg_greeks(self):
        totals = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}

        for _, pos in self.portfolio.iterrows():
            g = greeks(
                S=self.S,
                K=pos["K"],
                T=pos["T"],
                r=self.r,
                sigma=self.sigma,
                option_type=pos["kind"],  
                q=self.q
            )

            # call methods
            totals["delta"] += g.delta() * pos["qty"]
            totals["gamma"] += g.gamma() * pos["qty"]
            totals["theta"] += g.theta() * pos["qty"]
            totals["vega"]  += g.vega()  * pos["qty"]
            totals["rho"]   += g.rho()   * pos["qty"]

        return totals
    
    def scenario_taylor(self, dS=0.0, dsigma=0.0, dr=0.0, dt=0.0):
        """Approximate ΔV using Taylor expansion of Greeks."""
        g = self.agg_greeks()
        dV = (
            g["delta"] * dS +
            0.5 * g["gamma"] * (dS ** 2) +
            g["vega"] * dsigma +
            g["rho"] * dr +
            g["theta"] * dt
        )
        return dV

    def scenario_revaluation(self, dS=0.0, dsigma=0.0, dr=0.0):
        """Full revaluation of portfolio under shocks."""
        shocked_S = self.S + dS
        shocked_sigma = self.sigma + dsigma
        shocked_r = self.r + dr

        new_val, base_val = 0.0, 0.0
        for _, pos in self.portfolio.iterrows():
            # shocked valuation
            new_val += black_scholes.black_scholes(
                S=shocked_S, K=pos["K"], T=pos["T"], r=shocked_r,
                sigma=shocked_sigma, option=pos["kind"]
            ) * pos["qty"]

            # base valuation
            base_val += black_scholes.black_scholes(
                S=self.S, K=pos["K"], T=pos["T"], r=self.r,
                sigma=self.sigma, option=pos["kind"]
            ) * pos["qty"]

        return new_val - base_val
    def scenario_time_decay(self, days=[1, 7, 30]):
        """
        Compute portfolio value and Greeks after advancing time (dt).
        days : list of integers representing calendar days forward.
        """
        results = []

        for d in days:
            dt = d / 252  # assume 252 trading days per year
            totals = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
            port_val = 0.0

            for _, pos in self.portfolio.iterrows():
                # reduce maturity
                T_new = max(pos["T"] - dt, 1e-6)

                g = greeks(
                    S=self.S, K=pos["K"], T=T_new,
                    r=self.r, sigma=self.sigma,
                    option_type=pos["kind"], q=self.q
                )
                port_val += black_scholes.black_scholes(
                    S=self.S, K=pos["K"], T=T_new,
                    r=self.r, sigma=self.sigma, option=pos["kind"]
                ) * pos["qty"]

                totals["delta"] += g.delta() * pos["qty"]
                totals["gamma"] += g.gamma() * pos["qty"]
                totals["theta"] += g.theta() * pos["qty"]
                totals["vega"]  += g.vega()  * pos["qty"]
                totals["rho"]   += g.rho()   * pos["qty"]

            results.append({
                "days": d,
                "value": port_val,
                **totals
            })

        return pd.DataFrame(results)
    
    def pnl_attribution(self, dS=0.0, dsigma=0.0, dr=0.0, dt=0.0):
        """
        Break down approximate ΔV into contributions from Delta, Gamma, Vega, Rho, Theta.
        """
        g = self.agg_greeks()

        contribution = {
            "Delta": g["delta"] * dS,
            "Gamma": 0.5 * g["gamma"] * (dS ** 2),
            "Vega": g["vega"] * dsigma,
            "Rho": g["rho"] * dr,
            "Theta": g["theta"] * dt
        }

        total = sum(contribution.values())
        contribution["Total (approx)"] = total
        return contribution
    
class StressTester:
    def __init__(self, portfolio, S, r, sigma, q=0.0):
        self.portfolio = portfolio
        self.S = S
        self.r = r
        self.sigma = sigma
        self.q = q

        # compute base portfolio value
        self.base_val = sum(
            black_scholes.black_scholes(
                S=self.S, K=pos["K"], T=pos["T"],
                r=self.r, sigma=self.sigma, option=pos["kind"]
            ) * pos["qty"]
            for _, pos in self.portfolio.iterrows()
        )

    def revalue_portfolio(self, S, r, sigma, dt):
        """Helper: reprice portfolio under shocked market state."""
        val = 0.0
        for _, pos in self.portfolio.iterrows():
            T_new = max(pos["T"] - dt, 1e-6)
            val += black_scholes.black_scholes(
                S=S, K=pos["K"], T=T_new,
                r=r, sigma=sigma, option=pos["kind"]
            ) * pos["qty"]
        return val

    def stress_grid(self, spot_shocks, vol_shocks, rate_shocks, time_shocks):
        """Generate stress test grid of P&L values."""
        results = []
        for dr in rate_shocks:
            for dt_days in time_shocks:
                dt = dt_days / 252
                for ds in spot_shocks:
                    for dv in vol_shocks:
                        shocked_S = self.S * (1 + ds)
                        shocked_sigma = max(1e-6, self.sigma * (1 + dv))
                        shocked_r = self.r + dr

                        new_val = self.revalue_portfolio(shocked_S, shocked_r, shocked_sigma, dt)
                        pnl = new_val - self.base_val

                        results.append({
                            "dS_pct": ds * 100,
                            "dVol_pct": dv * 100,
                            "dR_pct": dr * 100,
                            "dt_days": dt_days,
                            "PnL": pnl
                        })

        return pd.DataFrame(results)

class MonteCarloEngine:
    def __init__(self, portfolio_df, S0, r, sigma, q=0.0, random_state=42):
        """
        Monte Carlo engine for VaR/ES with delta–gamma comparison.
        portfolio_df : DataFrame with ['kind','K','T','qty']
        S0           : spot price
        r            : risk-free rate
        sigma        : volatility (annualised)
        q            : dividend yield
        """
        self.portfolio = portfolio_df
        self.S0 = float(S0)
        self.r = float(r)
        self.sigma = float(sigma)
        self.q = float(q)
        self.rng = np.random.default_rng(random_state)

        # base portfolio value
        self.base_value = self._portfolio_value(S0, r, sigma, decay_years=0.0)

    def simulate_ST(self, horizon_days, n_paths=50000, mu=None, antithetic=True):
        """Simulate terminal spot under GBM."""
        h = horizon_days / 252.0
        mu_eff = self.r if mu is None else mu

        if antithetic:
            m = n_paths // 2
            Z = self.rng.standard_normal(m)
            Z = np.concatenate([Z, -Z])
            if Z.size < n_paths:
                Z = np.concatenate([Z, self.rng.standard_normal(1)])
        else:
            Z = self.rng.standard_normal(n_paths)

        drift = (mu_eff - self.q - 0.5 * self.sigma**2) * h
        diff = self.sigma * np.sqrt(h) * Z
        return self.S0 * np.exp(drift + diff)

    def full_reval_pnl(self, ST, horizon_days):
        """Full revaluation PnL: new portfolio value - base."""
        h = horizon_days / 252.0
        vals = np.empty_like(ST, dtype=float)
        for i in range(ST.size):
            vals[i] = self._portfolio_value(ST[i], self.r, self.sigma, decay_years=h)
        return vals - self.base_value

    def delta_gamma_pnl(self, ST, horizon_days, portfolio_greeks):
        """Delta–Gamma–Theta approximation."""
        h = horizon_days / 252.0
        dS = ST - self.S0
        return (portfolio_greeks["delta"] * dS +
                0.5 * portfolio_greeks["gamma"] * dS**2 +
                portfolio_greeks["theta"] * h)

    def var_es(self, pnl, alpha=0.95):
        """Return VaR and ES (positive losses)."""
        pnl_sorted = np.sort(pnl)
        q_idx = int(np.floor((1 - alpha) * pnl_sorted.size))
        q_idx = max(0, min(q_idx, pnl_sorted.size - 1))
        var = -pnl_sorted[q_idx]
        tail = pnl_sorted[:q_idx+1]
        es = -tail.mean() if tail.size > 0 else np.nan
        return float(var), float(es)

    def compare_var_es(self, horizon_days, risk_obj, n_paths=50000, alpha_list=(0.95,0.99), mu=None):
        """Compare delta–gamma vs full revaluation VaR/ES."""
        g = risk_obj.agg_greeks()
        base_greeks = {"delta": g["delta"], "gamma": g["gamma"], "theta": g["theta"]}

        ST = self.simulate_ST(horizon_days, n_paths, mu=mu)
        pnl_full = self.full_reval_pnl(ST, horizon_days)
        pnl_dg = self.delta_gamma_pnl(ST, horizon_days, base_greeks)

        rows = []
        for a in alpha_list:
            var_f, es_f = self.var_es(pnl_full, a)
            var_d, es_d = self.var_es(pnl_dg, a)
            rows.append({
                "h_days": horizon_days,
                "alpha": a,
                "VaR_full": var_f,
                "ES_full": es_f,
                "VaR_dg": var_d,
                "ES_dg": es_d,
                "dVaR": var_d - var_f,
                "dES": es_d - es_f
            })

        # error metrics
        rmse = float(np.sqrt(np.mean((pnl_dg - pnl_full) ** 2)))
        tail_cut = np.quantile(pnl_full, 0.05)
        tail_mask = pnl_full <= tail_cut
        tail_abs_err = float(np.mean(np.abs(pnl_dg[tail_mask] - pnl_full[tail_mask]))) if np.any(tail_mask) else np.nan

        summary = pd.DataFrame(rows)
        summary["RMSE_all"] = rmse
        summary["AbsErr_tail5"] = tail_abs_err
        return summary, pnl_full, pnl_dg, ST

    # ---------- helpers ----------
    def _portfolio_value(self, S, r, sigma, decay_years):
        total = 0.0
        for _, pos in self.portfolio.iterrows():
            T_new = max(float(pos["T"]) - decay_years, 1e-6)
            price = black_scholes.black_scholes(
                S=float(S), K=float(pos["K"]), T=T_new,
                r=float(r), sigma=float(sigma),
                option=str(pos["kind"])
            )
            total += price * float(pos["qty"])
        return total

    # ---------- plotting ----------
    def plot_histogram(self, pnl, alpha=0.95, title="PnL Distribution"):
        pnl_sorted = np.sort(pnl)
        q_idx = int(np.floor((1 - alpha) * pnl_sorted.size))
        var = -pnl_sorted[q_idx]
        es = -pnl_sorted[:q_idx+1].mean()

        plt.figure()
        plt.hist(pnl, bins=100)
        plt.axvline(-var, linestyle="--", label=f"VaR {int(alpha*100)}% = {var:.2f}")
        plt.axvline(-es, linestyle=":", label=f"ES {int(alpha*100)}% = {es:.2f}")
        plt.xlabel("PnL")
        plt.ylabel("Count")
        plt.title(title)
        plt.legend()
        plt.show()

    def plot_qq(self, pnl_full, pnl_dg, title="Q-Q Comparison"):
        n = min(len(pnl_full), len(pnl_dg))
        x = np.sort(pnl_full)[:n]
        y = np.sort(pnl_dg)[:n]

        plt.figure()
        plt.plot(x, y, marker=".", linestyle="none")
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        plt.plot([lo, hi], [lo, hi], "k--")
        plt.xlabel("Full revaluation PnL")
        plt.ylabel("Delta-Gamma PnL")
        plt.title(title)
        plt.show()

    def plot_all(self, pnl_full, pnl_dg, alpha=0.95, horizon_days=1):
        self.plot_histogram(pnl_full, alpha, f"Full Revaluation: PnL ({horizon_days}d)")
        self.plot_histogram(pnl_dg, alpha, f"Delta-Gamma: PnL ({horizon_days}d)")
        self.plot_qq(pnl_full, pnl_dg, f"Q-Q Comparison ({horizon_days}d)")
