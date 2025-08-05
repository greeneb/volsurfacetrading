# region imports
from AlgorithmImports import *
from scipy.interpolate import SmoothBivariateSpline
import numpy as np
from collections import deque
from sklearn.decomposition import PCA
from datetime import timedelta
# endregion

class VolatilitySurfaceMomentum(QCAlgorithm):
    def Initialize(self):
        # Set backtest period and initial capital
        self.SetStartDate(2025, 3, 8)
        self.SetEndDate(2025, 4, 8)
        self.SetCash(1000000)

        # Underlying assets to monitor
        self.symbols = ["AAPL", "TSLA", "NVDA", "AMZN", "GOOGL", "MSFT", "META"]

        # Dictionaries to store key information per asset
        self.underlying_symbols = {}  # Equity symbols
        self.option_symbols = {}      # Option chains
        self.spline_models = {}       # Latest fitted IV surface
        self.spline_history = {s: deque(maxlen=10) for s in self.symbols}  # Surface history for PCA
        self.positions = {}           # Active option positions
        self.realized_vol = {s: deque(maxlen=20) for s in self.symbols}  # For historical RV calc

        # VIX sentiment data (proxy for market fear, better w/ Sentiment Analysis)
        self.vixSymbol = self.AddData(CBOE, "VIX", Resolution.Daily).Symbol
        self.vix_window = 20
        self.vix_history = deque(maxlen=self.vix_window)

        # Strategy parameters (consider making probabilistic later)
        self.max_trades_per_day = 3  # Cap daily activity
        self.trades_today = 0
        self.max_holding_days = 20
        self.stop_loss_pct = -0.14  # Consider dynamic VaR threshold
        self.take_profit_pct = 0.40 # Consider percentile-based exit
        self.delta_threshold = 0.25 # Delta-neutrality trigger

        # Initialize equity and options per ticker
        for ticker in self.symbols:
            eq = self.AddEquity(ticker, Resolution.Daily).Symbol
            self.underlying_symbols[ticker] = eq
            opt = self.AddOption(ticker, Resolution.Daily)
            opt.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-20, 20).Expiration(10, 45))
            opt.PriceModel = OptionPriceModels.CrankNicolsonFD()
            self.option_symbols[ticker] = opt.Symbol

        # Warm up & schedule volatility surface fit
        self.SetWarmUp(timedelta(days=3))
        self.Schedule.On(self.DateRules.EveryDay(), self.TimeRules.At(9, 40), self.FitVolSurface)

    def FitVolSurface(self):
        # Fit a spline surface over implied vol (IV) by moneyness and DTE
        for ticker, opt_symbol in self.option_symbols.items():
            chain = self.OptionChain(opt_symbol)
            if not chain: continue

            # Select valid contracts for fitting
            contracts = [c for c in chain if c.ImpliedVolatility > 0 and c.UnderlyingLastPrice > 0]
            if len(contracts) < 5: continue

            try:
                K = [c.Strike for c in contracts]
                S = [c.UnderlyingLastPrice for c in contracts]
                M = [k/s - 1 for k, s in zip(K, S)]  # Moneyness = (K/S) - 1
                DTE = [(c.Expiry.date() - self.Time.date()).days for c in contracts]
                IV = [c.ImpliedVolatility for c in contracts]

                # Fit 2D spline surface: IV = f(moneyness, DTE)
                spline = SmoothBivariateSpline(M, DTE, IV, kx=3, ky=3, s=1)
                self.spline_models[ticker] = spline
                self.spline_history[ticker].append(spline)
            except Exception as e:
                self.Debug(f"Spline error {ticker}: {e}")

    def OnData(self, slice: Slice):
        if self.vixSymbol not in self.Securities: return

        self.UpdateVixRollingAvg()
        vix_mean = np.mean(self.vix_history) if len(self.vix_history) >= 5 else None
        self.trades_today = 0

        active_underlyings = {pos["underlying"] for pos in self.positions.values()}

        for ticker in self.symbols:
            if ticker in active_underlyings: continue  # Skip if active
            if ticker not in self.spline_models or len(self.spline_history[ticker]) < 5: continue

            spline = self.spline_models[ticker]
            prev_spline = self.spline_history[ticker][-2]
            chain = slice.OptionChains.get(self.option_symbols[ticker], None)
            if not chain: continue

            contracts = [c for c in chain if c.AskPrice > 0 and c.OpenInterest > 10]
            if not contracts: continue

            # Group contracts by days to expiration
            grouped = {}
            for c in contracts:
                dte = (c.Expiry.date() - self.Time.date()).days
                if 10 <= dte <= 45:
                    grouped.setdefault(dte, []).append(c)
            if not grouped: continue

            # Choose DTE based on VIX regime
            chosen_dte = min(grouped.keys(), key=lambda d: abs(d - (15 if vix_mean and vix_mean > 20 else 30)))
            contracts = grouped[chosen_dte]
            spot = contracts[0].UnderlyingLastPrice

            # Moneyness range to observe skew/smile
            mon = np.linspace(-0.25, 0.25, 11)
            iv_now = np.array([spline.ev(m, chosen_dte) for m in mon])
            iv_prev = np.array([prev_spline.ev(m, chosen_dte) for m in mon])

            # Compute curvature as second derivative of IV across moneyness
            curvature_now = np.gradient(np.gradient(iv_now, mon), mon)
            curvature_prev = np.gradient(np.gradient(iv_prev, mon), mon)
            curvature_momentum = np.mean(curvature_now - curvature_prev)

            rv = self.ComputeRealizedVol(ticker)
            iv_atm = spline.ev(0.0, chosen_dte)
            iv_rv_diff = iv_atm - rv if rv else 0  # Volatility risk premium

            # PCA to decompose level, skew, smile
            iv_surface_history = [[s.ev(m, chosen_dte) for m in mon] for s in list(self.spline_history[ticker])[-5:]]
            try:
                pca = PCA(n_components=3)
                pca.fit(iv_surface_history)
                pc_now = pca.transform([iv_surface_history[-1]])[0]
                pc_prev = pca.transform([iv_surface_history[-2]])[0]
                pca_level_change = pc_now[0] - pc_prev[0]
                pca_skew_change = pc_now[1] - pc_prev[1]
                pca_smile_change = pc_now[2] - pc_prev[2]
            except: continue

            # Signal conditions (thresholds could be made probabilistic or quantile-based), this quantitative apporach (modification) would be more realisitic.
            # Add sentiment Analysis
            if curvature_momentum > 0.01 and iv_rv_diff > 0.02:
                if abs(pca_skew_change) < 0.01 and abs(pca_smile_change) < 0.01:
                    continue
                if iv_rv_diff > 0.02:
                    if pca_skew_change > 0:
                        self.EnterStrangle(contracts, spot, ticker, direction=-1)  # Sell IV
                    else:
                        self.EnterStraddle(contracts, spot, ticker, direction=1)   # Buy IV
                elif iv_rv_diff < -0.02:
                    self.EnterStrangle(contracts, spot, ticker, direction=-1)      # IV is overpriced

            if self.trades_today >= self.max_trades_per_day:
                break

        self.ManagePositions(slice)

    def EnterStraddle(self, contracts, spot, ticker, direction=1):
        # Open straddle: same strike call & put at ATM
        call = self.PickStrike(contracts, spot, OptionRight.Call)
        put = self.PickStrike(contracts, spot, OptionRight.Put)
        if call and put:
            # Consider: Adjust size based on portfolio value (e.g., risk 0.07%) otherwise we're only trading very small contract quantities.
            self.MarketOrder(call.Symbol, direction)
            self.MarketOrder(put.Symbol, direction)
            now = self.Time
            self.positions[call.Symbol] = {"entry_time": now, "entry_price": call.AskPrice, "direction": direction, "underlying": self.underlying_symbols[ticker]}
            self.positions[put.Symbol] = {"entry_time": now, "entry_price": put.AskPrice, "direction": direction, "underlying": self.underlying_symbols[ticker]}
            self.trades_today += 1
            self.Log(f"[STRADDLE {('BUY' if direction > 0 else 'SELL')}] {ticker} | CALL {call.Strike} | PUT {put.Strike}")
            if direction == -1: self.DeltaHedge(ticker, self.CurrentSlice)

    def EnterStrangle(self, contracts, spot, ticker, direction=1):
        # Open strangle: OTM call/put (±5%)
        call = self.PickStrike(contracts, spot * 1.05, OptionRight.Call)
        put = self.PickStrike(contracts, spot * 0.95, OptionRight.Put)
        if call and put:
            self.MarketOrder(call.Symbol, direction)
            self.MarketOrder(put.Symbol, direction)
            now = self.Time
            self.positions[call.Symbol] = {"entry_time": now, "entry_price": call.AskPrice, "direction": direction, "underlying": self.underlying_symbols[ticker]}
            self.positions[put.Symbol] = {"entry_time": now, "entry_price": put.AskPrice, "direction": direction, "underlying": self.underlying_symbols[ticker]}
            self.trades_today += 1
            self.Log(f"[STRANGLE {('BUY' if direction > 0 else 'SELL')}] {ticker} | CALL {call.Strike} | PUT {put.Strike}")
            if direction == -1: self.DeltaHedge(ticker, self.CurrentSlice)

    def DeltaHedge(self, ticker, slice=None):
        # Maintain near-zero net delta
        net_delta = 0
        if slice is None:
            slice = self.CurrentSlice

        for chain in slice.OptionChains.values():
            for contract in chain:
                if contract.Symbol in self.positions:
                    if self.positions[contract.Symbol]["underlying"] == self.underlying_symbols[ticker]:
                        net_delta += contract.Greeks.Delta * self.Portfolio[contract.Symbol].Quantity

        hedge_qty = -int(round(net_delta))
        if abs(hedge_qty) > 0:
            self.Debug(f"Delta hedge for {ticker}: net delta={net_delta:.2f}, hedge qty={hedge_qty}")
            self.MarketOrder(self.underlying_symbols[ticker], hedge_qty)

    def ManagePositions(self, slice):
        # Monitor and manage open positions
        net_deltas = {s: 0 for s in self.symbols}

        for symbol, pos in list(self.positions.items()):
            if not self.Portfolio[symbol].Invested:
                self.positions.pop(symbol, None)
                continue

            days_held = (self.Time - pos["entry_time"]).days
            entry = pos["entry_price"]
            curr = self.Securities[symbol].Price
            pnl = (curr - entry) / entry * pos["direction"]

            for chain in slice.OptionChains.values():
                for contract in chain:
                    if contract.Symbol == symbol:
                        net_deltas[pos["underlying"].Value] += contract.Greeks.Delta * self.Portfolio[contract.Symbol].Quantity

            # Liquidate based on fixed rules (consider probabilistic alternative or trailing stops)
            if pnl <= self.stop_loss_pct or pnl >= self.take_profit_pct or days_held > self.max_holding_days:
                self.Liquidate(symbol)
                self.positions.pop(symbol, None)

        for ticker in self.symbols:
            delta = net_deltas[ticker]
            if abs(delta) > self.delta_threshold:
                hedge_qty = -int(round(delta))
                if abs(hedge_qty) > 0:
                    self.Debug(f"[RE-HEDGE] {ticker}: delta={delta:.2f}, hedge_qty={hedge_qty}")
                    self.MarketOrder(self.underlying_symbols[ticker], hedge_qty)

    def PickStrike(self, contracts, target_strike, right):
        filtered = [c for c in contracts if c.Right == right and abs(c.Strike - target_strike) < 2]
        return max(filtered, key=lambda x: x.OpenInterest) if filtered else None

    def UpdateVixRollingAvg(self):
        if self.Securities[self.vixSymbol].HasData:
            self.vix_history.append(self.Securities[self.vixSymbol].Price)

    def ComputeRealizedVol(self, ticker, lookback=10):
        # RV estimated via standard deviation of daily returns
        symbol = self.underlying_symbols[ticker]
        hist = self.History(symbol, lookback + 1, Resolution.Daily)
        if hist.empty or len(hist.index) < lookback: return None
        try:
            prices = hist.loc[str(symbol)]['close']
            returns = prices.pct_change().dropna()
            return np.std(returns) * np.sqrt(252)
        except: return None

    def OnOrderEvent(self, order_event: OrderEvent):
        # Log all orders
        if order_event.Status in [OrderStatus.Filled, OrderStatus.Canceled, OrderStatus.Invalid]:
            self.Log(f"OrderEvent: {order_event.Symbol} | Qty={order_event.FillQuantity} | Status={order_event.Status} | Time={self.Time}")

    def OnSecuritiesChanged(self, changes): pass  # placeholder