from AlgorithmImports import *
from datetime import timedelta
import numpy as np
from QuantConnect.Securities import InitialMarginParameters
from collections import deque

class VolatilitySpreadEnhancedStrategy(QCAlgorithm):
    def Initialize(self):
        # Backtest settings
        self.SetStartDate(2018, 1, 1)
        self.SetEndDate(2022, 1, 1)
        self.SetCash(10_000_000)

        # Symbols to trade
        self.symbols = ["AAPL", "TSLA", "NVDA", "AMZN", "GOOGL", "MSFT", "META"]
        # Containers for securities
        self.underlyings = {}
        self.options = {}
        for ticker in self.symbols:
            equity = self.AddEquity(ticker, Resolution.Hour)
            equity.SetDataNormalizationMode(DataNormalizationMode.Raw)
            self.underlyings[ticker] = equity
            opt = self.AddOption(ticker, Resolution.Hour)
            opt.SetFilter(self.UniverseFilter)
            self.options[ticker] = opt

        # Indicators (SPY used for regime filtering)        
        self.spy = self.add_equity("SPY", Resolution.Hour)
        self.adx = self.ADX(self.spy.Symbol, 20, Resolution.Daily)
        self.ma50 = self.SMA(self.spy.Symbol, 50, Resolution.Daily)
        # VRP history per symbol
        self.vrpHistory = {s: deque(maxlen=60) for s in self.symbols}
        self.minHistory = 60

        # Strategy parameters
        self.stopLossPct = 0.3
        self.takeProfitPct = 0.2
        self.allocationPercent = 0.02
        self.maxDrawdownPct = 0.10
        self.vrpExitZ = 0.5
        self.vrpEntryZ = 1.5
        self.cooldownBars = 10
        self.histVolFilter = 0.5
        self.maintCushion = 1.2
        self.deltaBand = 0.10
        self.maxHoldBars = 24
        self.marginUsageLimit = 0.3

        # State per symbol
        self.globalHigh = 0
        self.highWaterMarks = {s: 0 for s in self.symbols}
        self.entryPremiums = {s: 0 for s in self.symbols}
        self.lotss = {s: 0 for s in self.symbols}
        self.peakProfits = {s: 0 for s in self.symbols}
        self.cooldowns = {s: 0 for s in self.symbols}
        self.holdBarss = {s: 0 for s in self.symbols}
        self.optionHoldings = {s: {} for s in self.symbols}

    def UniverseFilter(self, universe):
        return universe.Expiration(timedelta(days=3), timedelta(days=10))

    def OnData(self, data: Slice) -> None:
        # Portfolio-level drawdown guard
        if self.globalHigh == 0:
            self.globalHigh = self.Portfolio.TotalPortfolioValue
        currentValue = self.Portfolio.TotalPortfolioValue
        self.globalHigh = max(self.globalHigh, currentValue)
        if (self.globalHigh - currentValue) / self.globalHigh > self.maxDrawdownPct:
            return

        if self.IsWarmingUp or not self.adx.IsReady or not self.ma50.IsReady:
            return

        # Iterate symbols
        for ticker in self.symbols:
            # Per-symbol cooldown
            if self.cooldowns[ticker] > 0:
                self.cooldowns[ticker] -= 1
                continue

            # Update option holdings
            self.optionHoldings[ticker] = {
                h.Symbol: h for h in self.Portfolio.Values
                if h.Symbol.SecurityType == SecurityType.Option
                   and h.Symbol.Underlying == self.underlyings[ticker].Symbol
                   and h.Invested
            }

            # Historical volatility
            hist = self.History(self.underlyings[ticker].Symbol, 31, Resolution.Daily)
            if hist.empty: continue
            closes = hist['close'].unstack(level=0)[self.underlyings[ticker].Symbol]
            rets = closes.pct_change().dropna()
            histVol = np.std(rets) * np.sqrt(252)

            # Option chain
            chain = data.OptionChains.get(self.options[ticker].Symbol)
            if not chain: continue
            expiry = min(c.Expiry for c in chain)
            atm = sorted(chain, key=lambda c: abs(c.Strike - chain.Underlying.Price))
            calls = [c for c in atm if c.Right == OptionRight.Call and c.Expiry == expiry]
            puts = [p for p in atm if p.Right == OptionRight.Put and p.Expiry == expiry]
            if not calls or not puts: continue
            call, put = calls[0], puts[0]
            if call.ImpliedVolatility is None or put.ImpliedVolatility is None:
                continue
            iv = (call.ImpliedVolatility + put.ImpliedVolatility) / 2

            # VRP and z-score
            vrp = iv - histVol
            self.vrpHistory[ticker].append(vrp)
            if len(self.vrpHistory[ticker]) < self.minHistory: continue
            mu, sigma = np.mean(self.vrpHistory[ticker]), np.std(self.vrpHistory[ticker])
            if sigma == 0: continue
            z = (vrp - mu) / sigma

            # Regime filter on SPY
            spyPrice = self.Securities[self.spy.Symbol].Price
            if self.adx.Current.Value > 25 or abs(spyPrice / self.ma50.Current.Value - 1) > 0.01:
                continue

            # --- Exit Logic ---
            if self.lotss[ticker] > 0:
                self.holdBarss[ticker] += 1
                pnl = sum([h.UnrealizedProfit for h in self.optionHoldings[ticker].values()])
                self.peakProfits[ticker] = max(self.peakProfits[ticker], pnl)

                # Time stop
                if self.holdBarss[ticker] >= self.maxHoldBars:
                    self.LiquidatePositions(ticker)
                    continue
                # PnL stops
                entryPremium = self.entryPremiums[ticker] * self.lotss[ticker]
                if pnl >= entryPremium * self.takeProfitPct or pnl <= -entryPremium * self.stopLossPct:
                    self.LiquidatePositions(ticker)
                    continue
                # Trailing stop
                if pnl >= entryPremium * 0.15 and (self.peakProfits[ticker] - pnl) / self.peakProfits[ticker] > 0.05:
                    self.LiquidatePositions(ticker)
                    continue
                # VRP exit
                if abs(z) < self.vrpExitZ:
                    self.LiquidatePositions(ticker)
                    continue
                # Delta drift exit
                totalDelta = self.CalculateTotalDelta(ticker)
                if abs(totalDelta) > self.deltaBand:
                    self.LiquidatePositions(ticker)
                    continue
                # Expiry stop
                if expiry - self.Time <= timedelta(hours=72):
                    self.LiquidatePositions(ticker)
                    continue
                # Hedge delta
                self.DeltaHedge(ticker, totalDelta)

            # --- Entry Logic ---
            # Only long defined-risk strangles (no shorts to avoid margin calls)
            if self.lotss[ticker] == 0 and abs(z) > self.vrpEntryZ:
                # Skip if high hist vol
                if z > 0 and histVol > self.histVolFilter:
                    continue
                # Determine option pricing
                buyPrice = call.AskPrice + put.AskPrice
                if buyPrice <= 0:
                    continue
                # Scale by z-score entry strength
                scale = min(abs(z) / (3 * self.vrpEntryZ), 1)
                # Calculate margin requirement per lot for each vertical
                # Estimate margin for one bull call spread and one bear put spread
                callMargin = self.Securities[call.Symbol].BuyingPowerModel.GetInitialMarginRequirement(
                    InitialMarginParameters(self.Securities[call.Symbol], 1)
                ).Value + self.Securities[self.Securities[call.Symbol].Symbol].BuyingPowerModel.GetInitialMarginRequirement(
                    InitialMarginParameters(self.Securities[call.Symbol], 1)
                ).Value
                putMargin = self.Securities[put.Symbol].BuyingPowerModel.GetInitialMarginRequirement(
                    InitialMarginParameters(self.Securities[put.Symbol], 1)
                ).Value + self.Securities[self.Securities[put.Symbol].Symbol].BuyingPowerModel.GetInitialMarginRequirement(
                    InitialMarginParameters(self.Securities[put.Symbol], 1)
                ).Value
                marginPerLot = callMargin + putMargin
                # Determine max lots by margin usage
                maxLotsByMargin = int(self.Portfolio.MarginRemaining * self.allocationPercent * scale / marginPerLot)
                # Determine max lots by cash available
                maxLotsByCash = int(self.Portfolio.Cash * self.allocationPercent * scale / buyPrice)
                lots = min(maxLotsByMargin, maxLotsByCash)
                if lots <= 0:
                    continue

                # Build long strangle via vertical spreads around ATM
                strikeList = sorted({c.Strike for c in chain if c.Expiry == expiry})
                atmStrike = call.Strike
                try:
                    idx = strikeList.index(atmStrike)
                except ValueError:
                    continue
                # Call spread legs
                if idx + 1 < len(strikeList):
                    callLower, callUpper = atmStrike, strikeList[idx + 1]
                else:
                    callLower, callUpper = strikeList[idx - 1], atmStrike
                # Put spread legs
                if idx - 1 >= 0:
                    putLower, putUpper = strikeList[idx - 1], atmStrike
                else:
                    putLower, putUpper = atmStrike, strikeList[idx + 1]
                # Place long verticals
                bullCall = OptionStrategies.BullCallSpread(
                    self.options[ticker].Symbol,
                    callLower, callUpper,
                    expiry
                )
                bearPut = OptionStrategies.BearPutSpread(
                    self.options[ticker].Symbol,
                    putUpper, putLower,
                    expiry
                )
                self.Buy(bullCall, lots)
                self.Buy(bearPut, lots)

                # Record entry state
                self.entryPremiums[ticker] = buyPrice
                self.lotss[ticker] = lots
                self.peakProfits[ticker] = 0
                self.cooldowns[ticker] = self.cooldownBars
                self.holdBarss[ticker] = 0
                self.Debug(f"Entered long defined-risk strangle {ticker} | z={z:.2f} | lots={lots} | marginPerLot={marginPerLot}")

                # Initial delta hedge
                totalDelta = self.CalculateTotalDelta(ticker)
                self.DeltaHedge(ticker, totalDelta)

    def LiquidatePositions(self, ticker):
        # Close option legs
        for opt in list(self.optionHoldings[ticker].keys()):
            self.Liquidate(opt)
        # Close underlying hedge
        self.Liquidate(self.underlyings[ticker].Symbol)
        # Reset state
        self.entryPremiums[ticker] = 0
        self.lotss[ticker] = 0
        self.peakProfits[ticker] = 0
        self.holdBarss[ticker] = 0
        self.cooldowns[ticker] = self.cooldownBars
        self.Debug(f"Exited positions for {ticker}, cooldown started.")

    def CalculateTotalDelta(self, ticker) -> float:
        total = 0.0
        for sym, holding in self.optionHoldings[ticker].items():
            greeks = self.Securities[sym].Greeks
            if greeks:
                total += greeks.Delta * holding.Quantity
        return total

    def DeltaHedge(self, ticker, delta: float) -> None:
        if abs(delta) < self.deltaBand:
            return
        targetShares = -int(delta)
        currentShares = self.Portfolio[self.underlyings[ticker].Symbol].Quantity
        diff = targetShares - currentShares
        if diff != 0:
            self.MarketOrder(self.underlyings[ticker].Symbol, diff)
            self.Debug(f"Hedged {ticker} delta by {diff} shares.")
