# region imports
from AlgorithmImports import *
from scipy.interpolate import SmoothBivariateSpline
import numpy as np
from collections import deque
from sklearn.decomposition import PCA
# endregion

# SmoothBivariateSpline: To model the implied volatility surface as a smooth 2D surface across moneyness and time to expiry (DTE).
class volatilitySurface:
    def __init__(self, algorithm, options): #moneyness, dte, iv):
        self.algorithm = algorithm
        self.splines = {}
        # self.spline_history

    def get_iv(self, moneyness, dte):
        return self.spline.ev(moneyness, dte)

    def FitVolSurface(self):
        for ticker, opt_symbol in self.algorithm.option_symbols.items(): # for every tickers' options:
            chain = self.OptionChain(opt_symbol)
            if not chain: continue
            contracts = [c for c in chain if c.ImpliedVolatility > 0 and c.UnderlyingLastPrice > 0]
            if len(contracts) < 5: continue
            try:
                K = [c.Strike for c in contracts]
                S = [c.UnderlyingLastPrice for c in contracts]
                M = [k/s - 1 for k, s in zip(K, S)] # This helps in symmetric fitting (e.g. volatility smile) around ATM.
                DTE = [(c.Expiry.date() - self.Time.date()).days for c in contracts]
                IV = [c.ImpliedVolatility for c in contracts]
                spline = SmoothBivariateSpline(M, DTE, IV, kx=3, ky=3, s=1) # s is the smoothing factor (mildly smoothed)
                self.spline_models[ticker] = spline # compute spline surface per ticker
                self.spline_history[ticker].append(spline) # append new spline to spline_history
            except Exception as e:
                self.Debug(f"Spline error {ticker}: {e}")  

class VolSurfaceModel:
    """Encapsulates IV surface fitting and lookup."""
    def __init__(self):
        self._splines = {}

    def fit_surface(self, symbol, option_chain, timestamp):
        """
        Fit a 2D cubic spline over (strike, DTE) -> IV for a given option chain.
        Stores the spline internally keyed by symbol.
        """
        # Extract valid data points
        data = [(c.Strike, (c.Expiry - timestamp).days, c.ImpliedVolatility)
                for c in option_chain if c.ImpliedVolatility and (c.Expiry - timestamp).days >= 1]
        if len(data) < 5:
            return  # Not enough points

        strikes, dtes, ivs = zip(*data)
        # Fit cubic (kx=3, ky=3) with smoothing=1; fallback to quadratic if needed
        try:
            spline = SmoothBivariateSpline(strikes, dtes, ivs, kx=3, ky=3, s=1)
        except Exception:
            spline = SmoothBivariateSpline(strikes, dtes, ivs, kx=2, ky=2, s=1)
        self._splines[symbol] = spline

    def get_iv(self, symbol, strike, dte):
        """Return the interpolated IV for given inputs, or None if unavailable."""
        spline = self._splines.get(symbol)
        if not spline:
            return None
        return float(spline.ev(strike, dte))