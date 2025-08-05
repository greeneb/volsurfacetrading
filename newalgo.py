# region imports
from AlgorithmImports import *
from scipy.interpolate import SmoothBivariateSpline
from sklearn.decomposition import PCA
import numpy as np
import math
# endregion

class SentimentVolTrading(QCAlgorithm):
    def Initialize(self):
        # --- Basic settings ---
        self.SetStartDate(2019, 2, 15)
        self.SetEndDate(2019, 3, 25)
        self.SetCash(10_000_000)
        self.SetWarmUp(30)

        # --- Strategy parameters ---
        self.MAX_NAMES       = 30   # candidate universe size
        self.MAX_ACTIVE      = 10   # active trade slots
        self.SENT_WEIGHT     = 0.25
        self.GAP_WEIGHT      = 0.375
        self.VOL_WEIGHT      = 0.375
        self.ENTRY_THRESH    = 1.5
        self.EXTREME_THRESH  = 2.0
        self.STOP_LOSS       = 0.3
        self.TAKE_PROFIT     = 0.5
        self.DELTA_THRESH    = 0.1

        # --- Containers ---
        self.underlyings     = []       # symbols of ETF
        self.brainSentiment  = {}       # BrainSentimentIndicator
        self.optionSymbols   = {}       # map underlying -> option chain symbol
        self.latestChains    = {}       # cached OnData option chains
        self.splineModels    = {}       # per-symbol vol surface splines
        self.pcaHistory      = {}       # per-symbol PCA state
        self.data            = {}       # per-symbol signals & stats
        self.filtered        = []       # top-n symbols by signal
        self.positions       = {}       # active positions

        # --- Universe: ETF constituents ---
        etf = "OEF"
        self.universe_settings.resolution = Resolution.DAILY
        self.universe_settings.data_normalization_mode = DataNormalizationMode.RAW
        # add sentiment universe; filter function appends to self.underlyings
        self.add_universe(
            BrainSentimentIndicatorUniverse, 
            "BrainSentimentIndicatorUniverse", 
            Resolution.DAILY, 
            self.sentiment_universe_selection
        )
        # add ETF universe; filter function appends to self.underlyings
        self.AddUniverse(self.Universe.ETF(etf, Market.USA, self.universe_settings), self.ETFFilter)

        # --- Event-driven data caching ---
        self.latestChains = {}

        # --- Schedules ---
        self.Schedule.On( # Morning batch (post-open)
            self.DateRules.EveryDay(),
            self.TimeRules.At(10, 5),
            self.MorningRoutine
        )
        for h in range(10, 14):
            self.Schedule.On( # Hourly trading from 10:30 to 14:30
                self.DateRules.EveryDay(),
                self.TimeRules.At(h, 30),
                self.Trade
            )
        self.Schedule.On( # Stop-loss / Take-profit
            self.DateRules.EveryDay(),
            self.TimeRules.At(12, 0),
            self.StopTake
        )
        self.Schedule.On( # Stop-loss / Take-profit
            self.DateRules.EveryDay(),
            self.TimeRules.At(15, 20),
            self.StopTake
        )
        self.Schedule.On( # End-of-day delta hedge
            self.DateRules.EveryDay(),
            self.TimeRules.At(15, 30),
            self.DeltaHedge
        )

    def OnData(self, slice_data):
        # Cache option chains for event-driven access
        for chain in slice_data.OptionChains:
            self.latestChains[chain.Key] = chain.Value

    def ETFFilter(self, securities):
        """
        Universe selection: capture ETF constituents.
        """
        self.underlyings = [c.Symbol for c in securities]
        return self.underlyings
    
    def sentiment_universe_selection(self, alt_coarse):
        """
        Gets Brain Sentiment Data and stores it,
        passing nothing to universe itself
        """
        self.brain_universe_data = {d.symbol: d for d in alt_coarse}
        return []

    def OnSecuritiesChanged(self, changes):
        # Subscribe minute data for new underlyings & their options
        for sec in changes.AddedSecurities:
            if sec.Type == SecurityType.Equity and sec.Symbol in self.underlyings:
                self.AddEquity(sec.Symbol.Value, Resolution.Minute)
                opt = self.AddOption(sec.Symbol.Value, Resolution.Minute)
                # sparse filter: ±5 strikes around ATM, expirations 15–80 days
                opt.SetFilter(lambda u: u.IncludeWeeklys()
                                               .Strikes(-5, 5)
                                               .Expiration(15, 80))
                self.optionSymbols[sec.Symbol] = opt.Symbol

        # Remove unsubscribed symbols
        for sec in changes.RemovedSecurities:
            if sec.Symbol in self.optionSymbols:
                self.RemoveSecurity(self.optionSymbols[sec.Symbol])
                del self.optionSymbols[sec.Symbol]

    def MorningRoutine(self):
        """
        Runs once per day after open:
          1) build signals via batch history + sentiment
          2) fit vol surfaces on a sparse grid
          3) compute PCA + vol-gap
          4) form composite, pick top MAX_NAMES → then top MAX_ACTIVE
        """
        if self.IsWarmingUp: return

        # --- Batch history for realized vol (10-day) ---
        hist = self.History(
            [s for s in self.underlyings],
            11,
            Resolution.Daily
        )["close"].unstack(level=1).dropna()
        # --- Sentiment z-scores ---
        sent30, sentMom = [], []
        for sym in self.underlyings:
            if sym not in self.brainSentiment.keys(): continue
            data = self.brainSentiment[sym]
            s30 = data.sentiment_30_days
            s7  = data.sentiment_7_days
            if s30 is None or s7 is None: continue
            mom = s7 - s30
            sent30.append(s30); sentMom.append(mom)
            self.data.setdefault(sym, {})["sent30"] = s30
            self.data[sym]["sentMom"] = mom

        mu30, sig30 = np.mean(sent30), np.std(sent30)
        muM,  sigM  = np.mean(sentMom), np.std(sentMom)
        for sym in self.underlyings:
            if sym in self.data:
                d = self.data[sym]
                d["sent_z"]  = (d["sent30"] - mu30)/sig30 if sig30>0 else 0
                d["sentMom_z"] = (d["sentMom"] - muM)/sigM if sigM>0 else 0

        # --- Sparse vol-surface fit ---
        targetDTE = [20, 45, 75]
        for sym in self.underlyings:
            chain = self.latestChains.get(self.optionSymbols.get(sym))
            if not chain: continue
            S = self.Securities[sym].Price
            points = []
            for dte in targetDTE:
                # pick expiry nearest dte
                bucket = sorted(chain, key=lambda c: abs((c.Expiry - self.Time).days - dte))[:50]
                # pick 5 strikes: ATM, ±10%, ±20% moneyness
                strikes = [1.0, 1.1, 0.9, 1.2, 0.8]
                for m in strikes:
                    # find closest contract by |K/S - m + 1|
                    candidates = [c for c in bucket if c.UnderlyingLastPrice>0]
                    if not candidates: continue
                    k0 = min(candidates, key=lambda c: abs((c.Strike/S - 1) - (m-1)))
                    points.append(((k0.Strike/S - 1), (k0.Expiry - self.Time).days, k0.ImpliedVolatility))
            if len(points) < 5: continue
            m, d, iv = zip(*points)
            spline = SmoothBivariateSpline(m, d, iv, kx=3, ky=3, s=0)
            self.splineModels[sym] = spline

        # --- Compute vol-gap & realized vol ---
        gaps = []
        for sym in self.underlyings:
            d = self.data.setdefault(sym, {})
            # realized vol
            if sym not in hist: continue
            ret = np.log(hist[sym]/hist[sym].shift(1)).dropna()
            d["realized_vol"] = np.sqrt(252/10 * (ret[-10:]**2).sum())
            # predicted vol via spline at ATM
            sp = self.splineModels.get(sym)
            if sp is None: continue
            d["pred_vol"] = float(sp.ev(0.0, 30))
            gap = d["pred_vol"] - d["realized_vol"]
            gaps.append(gap)
            d["gap"] = gap
        muG, sigG = np.mean(gaps), np.std(gaps)
        for sym in self.underlyings:
            d = self.data.get(sym)
            if not d or "gap" not in d: continue
            d["gap_z"] = (d["gap"] - muG)/sigG if sigG>0 else 0

        # --- PCA on vol-surface dynamics ---
        for sym in list(self.splineModels.keys()):
            if sym not in self.pcaHistory:
                self.pcaHistory[sym] = deque(maxlen=2)
            # take two days of ATM slices to diff
            # (for brevity, reuse same spline twice if only one)
            iv_today = [self.splineModels[sym].ev(m,30) for m in np.linspace(-0.2,0.2,9)]
            iv_prev  = iv_today
            comp = PCA(3).fit_transform([iv_prev, iv_today])
            diff = comp[-1] - comp[0]
            self.pcaHistory[sym].append(diff)
            d = self.data.setdefault(sym, {})
            d["level_z" ], d["skew_z" ], d["smile_z"] = diff

        # --- Composite signal & filtering ---
        signals = []
        for sym, d in self.data.items():
            if all(k in d for k in ("sent_z","gap_z","level_z","skew_z","smile_z")):
                sig = (d["sent_z"]*self.SENT_WEIGHT
                      + d["gap_z"]*self.GAP_WEIGHT
                      + np.mean([d["level_z"],d["skew_z"],d["smile_z"]])*self.VOL_WEIGHT)
                d["signal"] = sig
                signals.append((sym, abs(sig)))
        signals.sort(key=lambda x: x[1], reverse=True)
        self.filtered = [s for s,_ in signals][:self.MAX_ACTIVE]

    def Trade(self):
        """Enter new positions on filtered symbols"""
        if self.IsWarmingUp: return
        for sym in self.filtered:
            if sym in self.positions: continue
            chain = self.latestChains.get(self.optionSymbols.get(sym))
            if not chain: continue
            # ATM straddle
            price = self.Securities[sym].Price
            atm = min(chain, key=lambda c: abs(c.Strike - price) if c.Expiry.days_to(self.Time) in range(25,35) else 999)
            call = [c for c in chain if c.Strike==atm.Strike and c.Right==OptionRight.Call][0]
            put  = [p for p in chain if p.Strike==atm.Strike and p.Right==OptionRight.Put][0]
            # sizing
            prem = (call.BidPrice+call.AskPrice)/2 + (put.BidPrice+put.AskPrice)/2
            rb   = 0.005*self.Portfolio.TotalPortfolioValue
            cap  = 0.05*self.Portfolio.TotalPortfolioValue
            loss = prem*100
            base = math.floor(rb/loss)
            qty  = max(1, min(base, math.floor(cap/loss)))
            if qty <1: continue
            self.MarketOrder(call.Symbol, qty)
            self.MarketOrder(put.Symbol, qty)
            self.positions[sym] = {"call": call, "put": put, "entry": prem, "qty": qty}

    def StopTake(self):
        """Check stop-loss/take-profit intraday"""
        if self.IsWarmingUp: return
        for sym,pos in list(self.positions.items()):
            c, p = pos["call"], pos["put"]
            if not self.Securities.ContainsKey(c.Symbol): continue
            cur = self.Securities[c.Symbol].Price + self.Securities[p.Symbol].Price
            pnl = (cur-pos["entry"])/pos["entry"]
            if pnl < -self.STOP_LOSS or pnl > self.TAKE_PROFIT:
                self.Liquidate(c.Symbol); self.Liquidate(p.Symbol)
                del self.positions[sym]

    def DeltaHedge(self):
        """End-of-day delta hedge"""
        if self.IsWarmingUp: return
        for sym,pos in self.positions.items():
            c, p = pos["call"], pos["put"]
            net = (c.Greeks.Delta + p.Greeks.Delta)*pos["qty"]*100
            if abs(net) > self.DELTA_THRESH*pos["qty"]*100:
                self.MarketOrder(sym, -round(net))

    # helper to compute days to expiry
    @staticmethod
    def days_to(self, date):
        return (self.Expiry - date).days
