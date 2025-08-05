# region imports
from AlgorithmImports import *
from scipy.interpolate import SmoothBivariateSpline
from collections import deque
from datetime import timedelta, datetime
import numpy as np
import math
# endregion

class SentimentVolTrading(QCAlgorithm):

# ----------------- Initialize ------------------ #
    def initialize(self):
        # --------------- Setup ----------------- #
        self.set_start_date(2019, 2, 15)
        self.set_end_date(2019, 3, 25)
        self.set_cash(10_000_000)
        self.set_warm_up(30)

        # --------------- Params ---------------- #
        etf = "OEF"
        self.VRP_LOOKBACK      = 20     # days for RV
        self.IV_DTE            = 30     # days to expiry
        self.DELTA_HEDGE_BAND  = 0.10   # re‐hedge when |Δ| > 10%
        self.LONG_STOP         = 0.50   # stop‐loss 50% for long
        self.SHORT_STOP        = 0.25   # stop‐loss 25% for short
        self.LONG_TAKE         = 1.00   # take‐profit 100% for long
        self.SHORT_TAKE        = 0.50   # take‐profit 50% for short
        self.PORTFOLIO_STOP    = 0.08   # 8% total drawdown
        self.ENTRY_THRESH      = 0.5    # composite signal threshold

        self.MAX_NAMES              = 30
        self.MAX_TRADES             = 10 # 5
        self.SENT_WEIGHT            = 2.0 / 8.0 # 1.0
        self.GAP_WEIGHT             = 3.0 / 8.0 # 1.0
        self.VOL_WEIGHT             = 3.0 / 8.0 # 1.0
        self.ENTRY_THRESH           = 2.0 # 1.5 # 1.0
        self.EXTREME_SENT           = 4.0 # 1.5

        # ---------------- Setup ---------------- #
        self.warmed = False
        self.slice = None
        
        # ------------- Containers -------------- #
        self.constituents           = [] # list of ETF constituents
        self.option_symbols         = {} # map constituent -> option chain symbol
        self.brain_universe_data    = {} # map constituent -> BrainSentimentData
        self.brain_volume_rolling   = {} # map constituent -> rolling volume
        self.spline_models          = {} # map constituent -> spline model
        self.pca_history            = {} # map constituent -> deque of PCA stats
        self.signal_data            = {} # map constituent -> dict of signals
        self.positions              = {} # dict of positions

        # -------------- Universe --------------- #
        self.universe_settings.resolution = Resolution.DAILY # TODO: hourly?
        self.universe_settings.data_normalization_mode = DataNormalizationMode.RAW
        # self.universe_settings.asynchronous = True # TODO: try this later
        self.add_universe(
            BrainSentimentIndicatorUniverse, 
            "BrainSentimentIndicatorUniverse", 
            Resolution.DAILY, 
            self.sentiment_universe_selection
        )
        self._universe = self.add_universe(self.universe.etf(etf, self.universe_settings, self.etf_constituents_filter))
        self.vix = self.AddData(CBOE, "VIX").Symbol # VIX for macro regime

        # -------------- Scheduled -------------- #
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(10,  0), self.get_signal_data)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(10, 30), self.trade)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(12,  0), self.stop_take)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(3,  30), self.delta_hedge)

        # --------------- Stats ----------------- #
        self.maxDrawdown = 0
        self.peakValue = 0 # self.portfolio.total_portfolio_value

        # TODO: create rolling history window in initialize here
        self.rolling_hist = self.history(self.constituents, timedelta(11), Resolution.DAILY)


# -------------- Runtime Methods ---------------- #
    def on_data(self, data: Slice):
        self.slice = data
        # TODO: Fix this, want to trigger event on last day before warmup ends so can have data to trade on first day
        if self.IsWarmingUp and self.time >= self.start_date + timedelta(days=28):
            self.warmed = True

    def trade(self):
        """
        Execute trades based on the computed signals. Called 40 minutes after market open.
        """
        if self.IsWarmingUp: return

        # sort symbols by composite signal descending
        candidates = [c for c in self.constituents if c in self.signal_data and all([self.signal_data[c]['composite_signal'], self.signal_data[c]['VRP_Z'], self.signal_data[c]['sentiment_buzz']])]
        if candidates:
            max_VRP = max([abs(self.signal_data[c]['VRP']) for c in candidates])
            max_SENT = max([abs(self.signal_data[c]['sentiment_buzz']) for c in candidates])
            self.log(f"{self.Time} [VRP] max volatility risk premium: {max_VRP:.2f}")
            self.log(f"{self.Time} [SENTIMENT] max sentiment buzz volume: {max_SENT:.2f}")
            self.log(f"{self.Time} [SIGNAL] {len(candidates)} stocks with signals")
        else:
            self.log(f"{self.Time} [SIGNAL] no signals")

        candidates = sorted(
            [s for s in candidates],
            key = lambda s: abs(self.signal_data[s]['composite_signal']),
            reverse = True
        )
        self.debug(f"{self.Time} [RANKED] {len(candidates)} stocks with signals, top 5: {[round(self.signal_data[c]['composite_signal'],2) for c in candidates[:5]]}")
        self.log(f"{self.Time} [RANKED] {len(candidates)} stocks with signals, top 5: {[round(self.signal_data[c]['composite_signal'],2) for c in candidates[:5]]}")
        
        to_trade = [s for s in candidates if abs(self.signal_data[s]['composite_signal']) > self.ENTRY_THRESH][:self.MAX_TRADES]

        # exit unwanted
        for sym, pos in list(self.positions.items()):
            if sym not in to_trade:
                self.log(f"{self.Time} [EXIT] {sym} signal decay: {self.signal_data[sym]['composite_signal']:.2f}")
                self.Liquidate(pos["call"])
                self.Liquidate(pos["put"])
                if pos["hedge"]:
                    self.Liquidate(pos["hedge"])
                del self.positions[sym]
        
        for sym in to_trade:
            if sym in self.positions: continue
            
            d = self.signal_data[sym]

            use_strangle = False # TODO: abs(d['composite_signal']) > self.EXTREME_SENT

            # Pick legs
            if sym not in self.option_symbols.keys(): continue
            chain = self.OptionChain(self.option_symbols[sym])
            if not chain: continue
            call_ct, put_ct = self.select_option_legs(
                option_chain=chain,
                underlying_price=self.securities[sym].Price,
                current_date=self.Time,
                expiry_days=30,
                use_strangle=use_strangle,
                delta_target=0.10
            )
            if not call_ct or not put_ct: continue

            # Position Sizing
            call_prem = (call_ct.BidPrice + call_ct.AskPrice) / 2
            put_prem = (put_ct.BidPrice + put_ct.AskPrice) / 2
            premium = call_prem + put_prem

            risk_budget = 0.005 * self.Portfolio.TotalPortfolioValue
            capital_cap = 0.05 * self.Portfolio.TotalPortfolioValue
            max_loss = premium * 100
            base_contracts = math.floor(risk_budget / max_loss)
            vol_adj = max(0.5, min(0.2 / d['realized_vol'], 1.5))
            sig_adj = 1 + 0.5 * min(2, abs(d['composite_signal'])-1)
            qty = int(max(1, min(base_contracts * vol_adj * sig_adj, math.floor(capital_cap / max_loss))))
            if qty < 1: continue

            # submit orders
            try:
                # long straddle if RV > IV
                if d['VRP'] > 0:
                    self.market_order(call_ct.Symbol, qty)
                    self.market_order(put_ct.Symbol, qty)
                    self.log(f"{self.Time} [TRADE] Entering {sym} LONG {'STRANGLE' if use_strangle else 'STRADDLE'} signal: {d['composite_signal']:.2f} qty: {qty} call: {call_ct.Strike} put: {put_ct.Strike}")
                    self.debug(f"{self.Time} [TRADE] Entering {sym} LONG {'STRANGLE' if use_strangle else 'STRADDLE'} signal: {d['composite_signal']:.2f} qty: {qty} call: {call_ct.Strike} put: {put_ct.Strike}")
                # short straddle if RV < IV
                if d['VRP'] < 0:
                    self.market_order(call_ct.Symbol, -qty)
                    self.market_order(put_ct.Symbol, -qty)
                    self.log(f"{self.Time} [TRADE] Entering {sym} SHORT {'STRANGLE' if use_strangle else 'STRADDLE'} signal: {d['composite_signal']:.2f} qty: {qty} call: {call_ct.Strike} put: {put_ct.Strike}")
                    self.debug(f"{self.Time} [TRADE] Entering {sym} SHORT {'STRANGLE' if use_strangle else 'STRADDLE'} signal: {d['composite_signal']:.2f} qty: {qty} call: {call_ct.Strike} put: {put_ct.Strike}")

                # record for hedging / stop loss / take profit tracking
                self.positions[sym] = {
                    "call": call_ct,
                    "put": put_ct,
                    "qty": qty,
                    "hedge": None,
                    "entry_premium": premium
                }
            except Exception as e:
                self.debug(f"{self.Time} [TRADE] Error placing order for {sym}: {e}")
                self.error(f"{self.Time} [TRADE] Error placing order for {sym}: {e}")

    def select_option_legs(
        self,
        option_chain: List,
        underlying_price: float,
        current_date: datetime,
        expiry_days: int = 30,
        use_strangle: bool = False,
        delta_target: float = 0.10
    ):
        """
        Select ATM straddle or 10-delta OTM strangle contracts.

        Parameters:
        - option_chain: list of OptionContract with attributes:
            .Strike (float), .Expiry (datetime), .Right ('call'/'put'), .Greeks.Delta (float)
        - underlying_price: current spot price
        - current_date: date of selection
        - expiry_days: target days to expiration
        - use_strangle: if True, select strangle; else straddle
        - delta_target: target delta for strangle legs

        Returns:
        - (call_contract, put_contract)
        """
        # Filter to approximate expiry window
        candidates = [
            c for c in option_chain
            if abs((c.Expiry - current_date).days - expiry_days) <= 5
        ]

        if not candidates: return None, None

        if not use_strangle:
            # ATM straddle: pick strike nearest spot
            # self.log(f"{self.Time} [STRADDLE] Underlying price: {underlying_price} DTE: {expiry_days}")
            K0 = min(candidates, key=lambda c: abs(c.Strike - underlying_price)).Strike
            call = next(c for c in candidates if c.Strike == K0 and c.Right == OptionRight.Call)
            put  = next(c for c in candidates if c.Strike == K0 and c.Right == OptionRight.Put)
            return call, put
        else:
            # OTM strangle: find nearest 10-delta call and put
            # self.log(f"{self.Time} [STRANGLE] Underlying price: {underlying_price} DTE: {expiry_days}")
            calls = [c for c in candidates if c.Right == OptionRight.Call and c.Greeks.Delta > 0]
            puts  = [c for c in candidates if c.Right == OptionRight.Put  and c.Greeks.Delta < 0]
            if not calls or not puts: return None, None
            call = min(calls, key=lambda c: abs(c.Greeks.Delta - delta_target))
            put  = min(puts,  key=lambda c: abs(abs(c.Greeks.Delta) - delta_target))
            return call, put

# ---------------- Data Methods ----------------- #

    def get_signal_data(self):
        if self.is_warming_up: return        

        # Macro regime indicators TODO
        # VIX
        # SPY Sentiment

        # Initialize Data
        for stock in self.constituents:
            if stock not in self.signal_data:
                self.signal_data[stock] = {
                    "predicted_vol": None,
                    "realized_vol": None,
                    "VRP_Z": None,
                    "VRP": None,
                    "sentiment_buzz": None,
                    "composite_signal": None,
                }

        # Fit vol surfaces
        volfit = 0
        for stock in self.constituents:
            volfit += self.fit_vol_surface(stock)
        self.log(f"{self.Time} [VOLFIT] fitted vol surfaces for {volfit} stocks")

        # IV-RV Mispricing --> calculate VRP
        lookback = 10
        raw_gaps = {}
        history = self.History(self.constituents, lookback+1, Resolution.Daily)
        history = history['close'].unstack(level=1).fillna(method='ffill').dropna()
        for stock in self.constituents:
            if stock not in self.option_symbols.keys(): continue
            chain = self.OptionChain(self.option_symbols[stock])
            atm = [c for c in chain if abs(c.Strike - c.UnderlyingLastPrice) < 0.01]
            if not atm: continue
            c = atm[0]
            hist = history.xs(stock)
            self.signal_data[stock]['predicted_vol'] = c.ImpliedVolatility # self.predicted_volatility(stock)
            self.signal_data[stock]['realized_vol'] = self.realized_volatility(stock, hist, lookback)
            if self.signal_data[stock]['predicted_vol'] is None or self.signal_data[stock]['realized_vol'] is None:
                continue
            # TODO: filter out extraneous ginormous predicted IVs
            raw_gaps[stock] = self.signal_data[stock]['realized_vol'] - self.signal_data[stock]['predicted_vol'] 
            self.signal_data[stock]['VRP'] = raw_gaps[stock]

        if not raw_gaps:
            return None

        # compute universe-wide mean and std
        gaps = np.array(list(raw_gaps.values()))
        mu_G, sigma_G = gaps.mean(), gaps.std()

        # store z-scores back in self.signals
        for stock, gap in raw_gaps.items():
            zG = abs(gap - mu_G) / sigma_G if sigma_G > 0 else 0
            self.signal_data[stock]['VRP_Z'] = zG
        self.log(f"{self.Time} [VRP] computed volatility risk premium for {len(raw_gaps)} stocks")
        self.log(f"{self.Time} [VRP] mean: {mu_G:.2f}, std: {sigma_G:.2f}")

        # Sentiment buzz volume
        sent = 0
        for stock in self.constituents:
            if stock not in self.brain_universe_data: continue
            # 7-day average of z-scores above 6-month volume average
            self.signal_data[stock]['sentiment_buzz'] = self.brain_universe_data[stock].total_buzz_volume_7_days
            sent += 1
        self.log(f"{self.Time} [SENTIMENT] computed sentiment buzz volume for {sent} stocks")

        # Composite signal
        for stock in self.constituents:
            if stock not in self.signal_data: continue
            if self.signal_data[stock]['VRP_Z'] is None or self.signal_data[stock]['sentiment_buzz'] is None:
                continue
            self.signal_data[stock]['composite_signal'] = self.SENT_WEIGHT * self.signal_data[stock]['sentiment_buzz'] + self.GAP_WEIGHT * self.signal_data[stock]['VRP_Z']

    def predicted_volatility(self, stock, dte=30):
        """
        Returns the ATM implied volatility for the given stock at `dte` days to expiration,
        using the previously fitted spline surface.
        TODO: incorporate sentiment into prediction???
        """
        if self.IsWarmingUp: return
        spline = self.spline_models.get(stock)
        if spline is None: return
        return float(spline.ev(0.0, dte))
     
    def realized_volatility(self, stock, history, lookback=10):
        """
        Computes the annualized realized volatility over the past `lookback` days
        using daily close prices.
        """
        if self.IsWarmingUp: return
        if len(history) < lookback + 1: return

        # Calculate log returns
        log_ret = np.log(history / history.shift(1)).dropna()
        # annualize the volatility
        return np.sqrt((252.0 / lookback) * np.sum(log_ret.tail(lookback)**2))

# ------------ Vol Surface Modeling ------------- #
    def fit_vol_surface(self, stock):
        """
        Fit a 2D cubic spline over (strike, DTE) -> IV for a given option chain.
        Stores the spline internally keyed by symbol.
        """
        if self.IsWarmingUp: return 0

        # Extract valid data points
        if stock not in self.option_symbols.keys(): return 0
        chain = self.OptionChain(self.option_symbols[stock])
        if not chain: return 0

        # Filter out contracts with no IV or less than 1 day to expiry
        contracts = [c for c in chain if c.ImpliedVolatility > 0 and c.UnderlyingLastPrice > 0]
        if len(contracts) < 5: return 0

        try:
            # Extract features
            K = [c.Strike for c in contracts]
            S = [c.UnderlyingLastPrice for c in contracts]
            M = [k/s - 1 for k, s in zip(K, S)]  # Moneyness = (K/S) - 1
            DTE = [(c.Expiry.date() - self.Time.date()).days for c in contracts]
            IV = [c.ImpliedVolatility for c in contracts]

            # Apply weighted fitting based on open interest
            weights = [max(1.0, math.sqrt(c.OpenInterest)) if c.OpenInterest > 0 else 1.0 for c in contracts]

            # Adaptive smoothing parameter based on data quality
            #s_param = max(1, len(contracts) / 20.0)

            # Fit 2D spline surface: IV = f(moneyness, DTE)
            spline = SmoothBivariateSpline(M, DTE, IV, kx=3, ky=3, s=100, w=weights)
            self.spline_models[stock] = spline
            # if stock not in self.spline_history.keys():
            #     self.spline_history[stock] = deque(maxlen=5)
            # self.spline_history[stock].append(spline)
            return 1 # for counting purposes
            # self.log(f"{self.Time} Fitted spline for {stock}")
        except Exception as e:
            self.error(f"{self.Time} Spline error {stock}: {e}")
            return 0 # for counting purposes

# ------------- Universe Selection -------------- #
    def sentiment_universe_selection(self, alt_coarse):
        """
        Gets Brain Sentiment Data and stores
         it, passing nothing to universe itself
        """
        self.brain_universe_data = {d.symbol: d for d in alt_coarse}
        return []
    
    def etf_constituents_filter(self, constituents):
        """
        Gets ETF constituent data and stores it, also passes constituents to universe
        """
        self.constituents = [c.symbol for c in constituents]
        return self.constituents

    def OnSecuritiesChanged(self, changes: SecurityChanges):
        if not self.warmed: return # for some reason, self.iswarmingup doesn't work here -- perhaps it's triggered too early

        for security in changes.RemovedSecurities:
            if security.symbol in self.option_symbols.keys():
                del self.option_symbols[security.symbol]
                self.log(f"{self.Time} [REMOVED] {security.symbol} from options universe")

        for security in changes.AddedSecurities:
            if security.symbol not in self.option_symbols.keys() and security.symbol in self.constituents:
                option = self.add_option(security.symbol, Resolution.DAILY)
                option.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-10, 10).Expiration(self.IV_DTE - 10, self.IV_DTE + 10))
                self.option_symbols[security.symbol] = option.symbol
                self.log(f"{self.Time} [ADDED] {security.symbol} to options universe")

    def on_warmup_finished(self):
        """
        Once warmup is finished, add options to universe
        """
        if not self.warmed:
            self.warmed = True
            for symbol in self.constituents:
                option = self.add_option(symbol, Resolution.DAILY)
                option.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-10, 10).Expiration(self.IV_DTE - 10, self.IV_DTE + 10))
                self.option_symbols[symbol] = option.symbol
                self.log(f"{self.Time} [ADDED] {symbol} to options universe")

# --------------- Risk Management --------------- #
    def delta_hedge(self):
        """
        Delta hedge all positions in the portfolio
        Called 40 minutes after market close
        """
        if self.IsWarmingUp: return

        # Hedge delta for each position
        for symbol, position in self.positions.items():
            call, put = position['call'], position['put']

            # Compute net delta
            call_delta = call.greeks.Delta
            put_delta = put.greeks.Delta
            net_delta = (call_delta + put_delta) * position['qty'] * 100  # 100 shares per contract

            # If larger than threshold, hedge
            if abs(net_delta) > self.DELTA_HEDGE_BAND * position['qty'] * 100:
                hedge_qty = -round(net_delta)
                self.MarketOrder(symbol, hedge_qty)
                self.positions[symbol]['hedge'] = symbol

        # Record portfolio value and drawdown
        pv = self.Portfolio.TotalPortfolioValue
        if pv > self.peakValue:
            self.peakValue = pv
        dd = (self.peakValue - pv) / self.peakValue
        if dd > self.maxDrawdown:
            self.maxDrawdown = dd
            if self.maxDrawdown > 0.10: 
                self.Debug(f"{self.time} [WARNING] Max drawdown exceeded: {self.maxDrawdown:.2%}")
                self.log(f"{self.time} [WARNING] Max drawdown exceeded: {self.maxDrawdown:.2%}")

    def stop_take(self):
        """
        Check for stop loss and take profit conditions
        Called at noon and 40 minutes before market close
        """
        if self.IsWarmingUp: return

        for symbol, position in list(self.positions.items()):
            call, put = position['call'], position['put']
            if not call or not put: continue
            call_price, put_price = self.Securities[call.symbol].Price, self.Securities[put.symbol].Price
            if not call_price or not put_price: continue
            current_prem = call_price + put_price
            entry_prem = position['entry_premium']
            pnl = (current_prem - entry_prem) / entry_prem

            if symbol not in self.signal_data:
                self.Liquidate(call.symbol)
                self.Liquidate(put.symbol)
            d = self.signal_data[symbol]

            multiplier = 1.0
            if abs(d['composite_signal']) > 2.0:
                multiplier = 1.2
            elif 1.5 < abs(d['composite_signal']) <= 2.0:
                multiplier = 1.0
            else:
                multiplier = 0.8
            
            stop = self.LONG_STOP / multiplier
            take = self.LONG_TAKE * multiplier

            # Check stop loss
            if pnl < -stop:
                self.Liquidate(call.symbol)
                self.Liquidate(put.symbol)
                if position.get('hedge'):
                    self.Liquidate(position['hedge'])
                del self.positions[symbol]
                self.Debug(f"{self.Time} [STOP LOSS] {symbol} stopped out at {pnl:.2%}")
                self.log(f"{self.Time} [STOP LOSS] {symbol} stopped out at {pnl:.2%}")


            # Check take profit
            elif pnl > take:
                self.Liquidate(call.symbol)
                self.Liquidate(put.symbol)
                if position.get('hedge'):
                    self.Liquidate(position['hedge'])
                del self.positions[symbol]
                self.Debug(f"{self.Time} [TAKE PROFIT] {symbol} taken at {pnl:.2%}")
                self.log(f"{self.Time} [TAKE PROFIT] {symbol} taken at {pnl:.2%}")