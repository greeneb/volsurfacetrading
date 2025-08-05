from AlgorithmImports import *
from scipy.interpolate import SmoothBivariateSpline
import numpy as np
from collections import deque




class SentimentSignal:
    """Tracks rolling sentiment and computes momentum signals."""
    def __init__(self, short_window=7, long_window=30):
        self.short_w = short_window
        self.long_w = long_window
        self.history = {}  # symbol -> deque of (timestamp, value)

    def update(self, symbol, timestamp, value):
        """Add a new sentiment datapoint."""
        dq = self.history.setdefault(symbol, deque(maxlen=self.long_w))
        dq.append((timestamp, value))

    def momentum(self, symbol):
        """Compute (short_ma - long_ma) if enough history, else None."""
        dq = self.history.get(symbol)
        if not dq or len(dq) < self.long_w:
            return None
        # Only use values (ignore timestamps)
        vals = [v for _, v in dq]
        short_ma = np.mean(vals[-self.short_w:])
        long_ma  = np.mean(vals)
        return short_ma - long_ma


class PositionManager:
    """Implements enter/exit logic and risk controls."""
    def __init__(self, algorithm, stop_loss=0.3, take_profit=1.0):
        self.algo = algorithm
        self.stop_loss  = stop_loss
        self.take_profit = take_profit
        self.active = {}  # underlying -> dict of position info

    def evaluate_and_trade(self, signals, vol_model):
        """
        Evaluate all symbols' signals and place trades.
        signals: dict symbol -> signal_score
        """
        # Clear outdated positions
        to_close = []
        for sym, pos in self.active.items():
            pnl = (self.algo.Securities[pos['contract']].Price - pos['entry_price']) / pos['entry_price']
            if pnl <= -self.stop_loss or pnl >= self.take_profit:
                to_close.append((sym, pos['contract']))
        for sym, contract in to_close:
            self.algo.Liquidate(contract)
            del self.active[sym]

        # Open new positions for top signals
        sorted_syms = sorted(signals, key=signals.get, reverse=True)[:25]
        for sym in sorted_syms:
            if sym in self.active:
                continue
            # TODO: Pick contract leg(s) and sizing logic
            chain = self.algo.CurrentSlice.OptionChains.get(sym)
            if not chain:
                continue
            # e.g. pick ATM nearest expiry
            atm_contract = sorted(chain, key=lambda c: abs(c.Strike - self.algo.Securities[sym].Price))[0]
            # Place one contract as example
            ticket = self.algo.MarketOrder(atm_contract.Symbol, 1)
            self.active[sym] = {
                'contract': atm_contract.Symbol,
                'entry_price': atm_contract.LastPrice
            }


class OptionsSentimentVolStrategy(QCAlgorithm):
    def Initialize(self):
        # Backtest settings
        self.SetStartDate(2018, 1, 1)
        self.SetEndDate(2022, 1, 1)
        self.SetCash(1_000_000)
        self.UniverseSettings.Resolution = Resolution.Daily

        # Modules
        self.vol_model = VolSurfaceModel()
        self.sentiment = SentimentSignal(short_window=7, long_window=30)
        self.positions = PositionManager(self, stop_loss=0.3, take_profit=1.0)

        # Universe: S&P 100 (placeholder list)
        sp100 = ["AAPL", "MSFT", "AMZN", "GOOG", "FB"]  # fill out full list
        self.symbols = [self.AddEquity(t, Resolution.Daily).Symbol for t in sp100]
        for sym in self.symbols:
            opt = self.AddOption(sym, Resolution.Daily)
            opt.SetFilter(lambda u: u.Strikes(-20, 20).Expiration(10, 45))

        # Schedule daily tasks
        self.Schedule.On(self.DateRules.EveryDay(), 
                         self.TimeRules.AfterMarketOpen("SPY", 10), 
                         Action(self.Rebalance))

    def Rebalance(self):
        """Fit surfaces, update signals, and execute trades."""
        # 1. Fit IV surfaces
        for sym in self.symbols:
            chain = self.OptionChains[sym]
            if chain:
                self.vol_model.fit_surface(sym, chain, self.Time)

        # 2. Update sentiment from custom data (stub - replace with real)
        for sym in self.symbols:
            # Example: pulling from a hypothetical indicator
            if sym in self.CurrentSlice.BrainSentiment:
                val = self.CurrentSlice.BrainSentiment[sym].Value
                self.sentiment.update(sym, self.Time, val)

        # 3. Compute combined signals
        signals = {}
        for sym in self.symbols:
            m = self.sentiment.momentum(sym)
            if m is None:
                continue
            # Example: combine with simple vol gap (stub)
            iv30 = self.vol_model.get_iv(sym, self.Securities[sym].Price, 30)
            rv10 = self.History(sym, 11, Resolution.Daily)['close'].pct_change().std() * np.sqrt(252)
            gap = (rv10 - iv30) if iv30 else 0
            signals[sym] = m + gap  # simple linear combo

        # 4. Let position manager handle entries/exits
        self.positions.evaluate_and_trade(signals, self.vol_model)

    def OnData(self, slice: Slice):
        # Required by QC; actual work in Rebalance
        pass

    def OnOrderEvent(self, order_event: OrderEvent):
        if order_event.Status == OrderStatus.Filled:
            self.Log(f"Filled: {order_event.Symbol} Qty: {order_event.FillQuantity}")

