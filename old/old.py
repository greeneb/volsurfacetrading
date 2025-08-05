# region imports
from AlgorithmImports import *
from scipy.interpolate import SmoothBivariateSpline
import numpy as np
from collections import deque
# endregion

class PensiveBrownSnake(QCAlgorithm):

# ----------------- Initialize ------------------ #
    def initialize(self):
        # --------------- Params ---------------- #
        etf = "OEF"

        # ---------------- Setup ---------------- #
        self.set_start_date(2018, 1, 1)
        self.set_end_date(2022, 1, 1)
        self.set_cash(10_000_000)
        
        # ------------- Containers -------------- #
        self.constituents = []                                                 # ETF constituents
        self.top_30 = []                                                       # Top 30 ETF constituents by absolute value of sentiment
        self.brain_universe_data = {}                                          # Brain Sentiment Universe data
        self.option_symbols = {}                                               # option symbols 
        self.spline_models = {}                                                # spline models per ticker
        self.spline_history = {}                                               # spline history per ticker
        self.realized_vol = {}                                                 # Realized Vol (Returns) per ticker  
        self.positions = {}                                                    # current positions
        #self.spline_history = {s: deque(maxlen=10) for s in self.constituents} # 10 recent IV_surfs per ticker
        #self.realized_vol = {s: deque(maxlen=20) for s in self.constituents}   # 20-window Realized Vol (Returns)

        # -------------- Universe --------------- #
        self.universe_settings.resolution = Resolution.DAILY
        self.add_universe(
            BrainSentimentIndicatorUniverse, 
            "BrainSentimentIndicatorUniverse", 
            Resolution.DAILY, 
            self.sentiment_universe_selection
        )
        self._universe = self.add_universe(self.universe.etf(etf, self.universe_settings, self.etf_constituents_filter))

        # -------------- Scheduled -------------- #
        self.schedule.On(DateRules.EveryDay(), TimeRules.AfterMarketOpen("SPY", 10), self.refresh_options)
        self.schedule.On(DateRules.EveryDay(), TimeRules.BeforeMarketClose("SPY", 40), self.trade)

        # --------------- Stats ----------------- #
        self.maxDrawdown = 0
        self.peakValue = self.portfolio.totalPortfolioValue

# -------------- Runtime Methods ---------------- #
    def on_data(self, data: Slice):
        return

    def trade(self):
        sent30 = {c: self.brain_universe_data[c].sentiment_30_days for c in self.constituents if c in self.brain_universe_data.keys()}
        sent7 = {c: self.brain_universe_data[c].sentiment_7_days for c in self.constituents if c in self.brain_universe_data.keys()}
        sentimentum = {c: sent7[c] - sent30[c] for c in self.constituents if c in self.brain_universe_data.keys()}
        self.top_30 = sorted(sent30.items(), key=lambda x: abs(x[1]), reverse=True)[:30] # top 30 by absolute value of sentiment

        self.fit_vol_surface() # fit vol surface for all tickers


# --------------- Helper Methods ---------------- #
    def fit_vol_surface(self):
        for ticker, opt_symbol in self.option_symbols.items(): # for every tickers' options:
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

        # data = [(c.Strike / c.underlying_last_price - 1, (c.Expiry - self.Time).days, c.ImpliedVolatility)
        #         for c in chain if c.ImpliedVolatility and (c.Expiry - self.Time).days >= 1]
        
        # # Ensure we have at least 5 data points
        # if len(data) < 5: return

        # # Unzip data into separate lists
        # moneyness, dtes, ivs = zip(*data)
        # # Normalize moneyness (K/S - 1) for symmetric fitting

        # # Fit cubic (kx=3, ky=3) with smoothing=1; fallback to quadratic if needed
        # try:
        #     spline = SmoothBivariateSpline(moneyness, dtes, ivs, kx=3, ky=3, s=None)
        # except Exception:
        #     spline = SmoothBivariateSpline(moneyness, dtes, ivs, kx=2, ky=2, s=None)

        # # self.debug(f"{self.Time} Fitted spline for {stock}")

        # # Store the fitted spline model
        # if stock not in self.spline_history.keys():
        #     self.spline_history[stock] = deque(maxlen=20)
        # self.spline_models[stock] = spline
        # self.spline_history[stock].append(spline)

    def sentiment_universe_selection(self, alt_coarse):
        self.brain_universe_data = {d.symbol: d for d in alt_coarse}
        return []
    
    def etf_constituents_filter(self, constituents):
        self.constituents = [c for c in constituents]
        return self.constituents

    def refresh_options(self):
        for ticker in self.constituents:
            if ticker not in self.option_symbols.keys():
                option = self.add_option(ticker, Resolution.DAILY)
                option.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-20, 20).Expiration(10, 45))
                self.option_symbols[ticker] = option.symbol

    def on_securities_changed(self, changes):
        for security in changes.AddedSecurities:
            if security.Symbol not in self.option_symbols.keys():
                option = self.add_option(security.Symbol, Resolution.DAILY)
                option.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-20, 20).Expiration(10, 45))
                self.option_symbols[security.Symbol] = option.symbol
        for security in changes.RemovedSecurities:
            if security.Symbol in self.option_symbols.keys():
                del self.option_symbols[security.Symbol]