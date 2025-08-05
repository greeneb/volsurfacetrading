# region imports
from AlgorithmImports import *
from scipy.interpolate import SmoothBivariateSpline
import numpy as np
import random
from collections import deque
# endregion

class SentimentVolTrading(QCAlgorithm):

# ----------------- Initialize ------------------ #
    def initialize(self):
        # ------------ TEST SETTINGS ------------ #


        # --------------- Params ---------------- #
        etf = "OEF"
        self.sentiment_weight       = 2.0 / 3.0 # 1.0
        self.gap_weight             = 4.0 / 3.0 # 1.0
        self.entry_thresh           = 1.5 # 1.0
        self.max_names              = 10 # 30
        self.extreme_sent           = 2.0 # 1.5
        self.stop_loss              = 0.4 # 0.7
        self.take_profit            = 1.5 # 2.0

        # ---------------- Setup ---------------- #
        self.set_start_date(2018, 1, 1)
        self.set_end_date(2018, 2, 1) # TODO: CHANGE, JUST FOR TESTING/COMPUTATIONAL PURPOSES
        # self.set_end_date(2022, 1, 1)
        self.set_cash(10_000_000)
        self.set_warm_up(30)
        self.slice = None
        
        # ------------- Containers -------------- #
        self.constituents           = []
        self.filtered               = []
        self.brain_universe_data    = {}
        self.spline_models          = {}
        self.spline_history         = {}
        self.data                   = {}
        self.positions              = {}
        self.option_symbols         = {}

        # -------------- Universe --------------- #
        self.universe_settings.resolution = Resolution.DAILY
        self.universe_settings.data_normalization_mode = DataNormalizationMode.RAW
        self.add_universe(
            BrainSentimentIndicatorUniverse, 
            "BrainSentimentIndicatorUniverse", 
            Resolution.DAILY, 
            self.sentiment_universe_selection
        )
        self._universe = self.add_universe(self.universe.etf(etf, self.universe_settings, self.etf_constituents_filter))

        # -------------- Scheduled -------------- #
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(9, 30), self.refresh_data)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(9, 40), self.trade)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(3, 20), self.stop_take)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(4, 40), self.delta_hedge)

        # --------------- Stats ----------------- #
        self.maxDrawdown = 0
        self.peakValue = 0 # self.portfolio.total_portfolio_value

# -------------- Runtime Methods ---------------- #
    def on_data(self, data: Slice):
        self.slice = data
        #self.refresh_options()

    def trade(self):
        """
        Execute trades based on the computed signals. Called 40 minutes after market open.
        """
        if self.IsWarmingUp: return

        # sort symbols by composite signal descending
        # TODO: do I want sort by abs(sentiment) instead?
        ranked = sorted(
            [s for s in self.data if self.data[s] and self.data[s]['composite_signal']],
            key = lambda s: abs(self.data[s]['composite_signal']),
            reverse = True
        )
        
        to_trade = [s for s in ranked if abs(self.data[s]['composite_signal']) > self.entry_thresh][:self.max_names]

        # exit unwanted
        for sym, pos in list(self.positions.items()):
            if sym not in to_trade:
                self.Liquidate(pos["call"])
                self.Liquidate(pos["put"])
                if pos["hedge"]:
                    self.Liquidate(pos["hedge"])
                del self.positions[sym]

        # enter new positions
        for sym in to_trade:
            if sym in self.positions: continue
            
            d = self.data[sym]
            
            # Determine whether to use a strangle or straddle
            use_strangle = abs(d['sentiment_z']) > self.extreme_sent

            # Pick legs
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

            # sizing logic
            target = (1.0/len(to_trade)) * self.Portfolio.TotalPortfolioValue
            premium = (call_ct.BidPrice + put_ct.BidPrice)/2 # TODO: divide by 2?
            qty = int(target / (premium * 100)) # 100 shares per contract
            if qty < 1: continue

            # submit orders
            self.market_order(call_ct.Symbol, qty)
            self.market_order(put_ct.Symbol, qty)
            self.debug(f"{self.Time} [TRADE] {sym} {qty} contracts of CALL: {call_ct.Symbol} and PUT: {put_ct.Symbol}")
            self.log(f"{self.Time} [TRADE] {sym} {qty} contracts of CALL: {call_ct.Symbol} and PUT: {put_ct.Symbol}")

            # record for hedging / stop loss / take profit tracking
            self.positions[sym] = {
                "call": call_ct,
                "put": put_ct,
                "qty": qty,
                "hedge": None,
                "entry_premium": premium,
                "stop" : premium * self.stop_loss,
                "take" : premium * self.take_profit
            }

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
            self.log(f"{self.Time} [STRADDLE] {underlying_price} {expiry_days}")
            K0 = min(candidates, key=lambda c: abs(c.Strike - underlying_price)).Strike
            call = next(c for c in candidates if c.Strike == K0 and c.Right == OptionRight.Call)
            put  = next(c for c in candidates if c.Strike == K0 and c.Right == OptionRight.Put)
            return call, put
        else:
            # OTM strangle: find nearest 10-delta call and put
            self.log(f"{self.Time} [STRANGLE] {underlying_price} {expiry_days}")
            calls = [c for c in candidates if c.Right == OptionRight.Call and c.Greeks.Delta > 0]
            puts  = [c for c in candidates if c.Right == OptionRight.Put  and c.Greeks.Delta < 0]
            if not calls or not puts: return None, None
            call = min(calls, key=lambda c: abs(c.Greeks.Delta - delta_target))
            put  = min(puts,  key=lambda c: abs(abs(c.Greeks.Delta) - delta_target))
            return call, put

# ---------------- Data Methods ----------------- #
    def refresh_data(self):
        """
        Called 30 minutes after market open to refresh data
        Populates self.data with relevant signals for each stock:
        - Sentiment 30 days indicator
        - Sentiment 7 days indicator
        - Sentiment momentum
        - Predicted volatility
        - Realized volatility
        - Volatility gap z-score
        - Sentiment z-score
        - Composite signal
        """
        if self.IsWarmingUp: return

        for stock in self.constituents:
            # fit vol surface for each stock
            self.fit_vol_surface(stock)
            # use vol surface and other data to get all relevant signals for trading logic
            self.data[stock] = {
                "sentiment_30": None,
                "sentiment_7": None,
                "sentiment_momentum": None,
                "vol_gap_z": None,
                "predicted_vol": None,
                "realized_vol": None,
                "sentiment_z": None,
                "composite_signal": None
            }
            self.sentiment_data(stock)
        self.filtered = sorted([s for s in self.constituents if s in self.data and self.data[s]['sentiment_30']], key=lambda s: abs(self.data[s]['sentiment_30']), reverse=True)[:self.max_names]
        
        # get vol gap and z-scores for all stocks
        self.compute_vol_gap_and_zscores()

        # compute composite signal for all stocks
        self.compute_sentiment_and_composite()

    def sentiment_data(self, stock):
        """
        Gets relevant sentiment data for a stock and returns it:
        - Sentiment 30 days indicator
        - Sentiment 7 days indicator
        - Sentiment momentum
        """
        # Get sentiment data
        if stock not in self.brain_universe_data:
            return None
        sentiment_30 = self.brain_universe_data[stock].sentiment_30_days
        sentiment_7 = self.brain_universe_data[stock].sentiment_7_days
        if sentiment_30 is None or sentiment_7 is None:
            return None

        # Compute sentiment momentum
        sentiment_momentum = sentiment_7 - sentiment_30

        self.data[stock]['sentiment_30'] = sentiment_30
        self.data[stock]['sentiment_7'] = sentiment_7
        self.data[stock]['sentiment_momentum'] = sentiment_momentum

    def predicted_volatility(self, stock, dte=30):
        """
        Returns the ATM implied volatility for the given stock at `dte` days to expiration,
        using the previously fitted spline surface.
        TODO: incorporate sentiment into prediction???
        """
        if self.IsWarmingUp: return
        spline = self.spline_models.get(stock)
        if spline is None:
            return None
        return float(spline.ev(0.0, dte))
     
    def realized_volatility(self, stock, history, lookback=10):
        """
        Computes the annualized realized volatility over the past `lookback` days
        using daily close prices.
        """
        if self.IsWarmingUp: return
        if len(history) < lookback + 1:
            return None

        # Calculate log returns
        log_ret = np.log(history / history.shift(1)).dropna()
        # annualize the volatility
        rv = np.sqrt((252.0 / lookback) * np.sum(log_ret.tail(lookback)**2))
        return rv

    def compute_vol_gap_and_zscores(self, lookback=10):
        """
        for each symbol in current universe, compute predicted IV30, realized vol,
        and standardize the vol-gap across symbols
        """
        if self.IsWarmingUp: return
        raw_gaps = {}
        history = self.History(self.filtered, lookback+1, Resolution.Daily)
        history = history['close'].unstack(level=1).fillna(method='ffill').dropna()
        for stock in self.filtered:
            pred_iv = self.predicted_volatility(stock)
            hist = history.xs(stock)
            rv = self.realized_volatility(stock, hist, lookback)
            self.data[stock]['predicted_vol'] = pred_iv
            self.data[stock]['realized_vol'] = rv
            if pred_iv is None or rv is None:
                continue
            raw_gaps[stock] = pred_iv - rv

        if not raw_gaps:
            return

        # compute universe-wide mean and std
        gaps = np.array(list(raw_gaps.values()))
        mu_G, sigma_G = gaps.mean(), gaps.std()

        # store z-scores back in self.signals
        for stock, gap in raw_gaps.items():
            zG = (gap - mu_G) / sigma_G if sigma_G > 0 else 0
            # ensure we have dict for signals
            if stock not in self.data:
                self.data[stock] = {}
            self.data[stock]['vol_gap_z'] = zG
 
        self.log(f"{self.Time} [GAP] computed vol gaps for {len(raw_gaps)} stocks")
        self.log(f"{self.Time} [GAP] mean: {mu_G:.2f}, std: {sigma_G:.2f}")

    def compute_sentiment_and_composite(self):
        """
        Standardize sentiment data across universe and compute entry signal
        """
        if self.IsWarmingUp: return
        # gather all momentums
        momentums = [d['sentiment_momentum'] for d in self.data.values() if d and d['sentiment_momentum']]
        if not momentums:
            return
        
        # compute mean and std
        momentums = np.array(momentums)
        mu_S, sigma_S = momentums.mean(), momentums.std()
        composite_count = 0

        for stock, d in self.data.items():
            if stock not in self.filtered:
                continue
            if d is None or d['sentiment_momentum'] is None:
                continue
            # compute z-score
            zS = (d['sentiment_momentum'] - mu_S) / sigma_S if sigma_S > 0 else 0
            d['sentiment_z'] = zS
            # compute composite signal
            composite_signal = (self.sentiment_weight * zS) + (self.gap_weight * d['vol_gap_z'])
            d['composite_signal'] = composite_signal
            composite_count += 1
        self.log(f"{self.Time} [COMPOSITE] computed composite signals for {composite_count} stocks")
        self.log(f"{self.Time} [SENTIMENT] mean: {mu_S:.2f}, std: {sigma_S:.2f}")

    def refresh_options(self):
        """
        Refresh options data
        """
        for ticker in self.constituents:
            if ticker not in self.option_symbols.keys():
                option = self.add_option(ticker, Resolution.DAILY)
                option.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-20, 20).Expiration(10, 45))
                self.option_symbols[ticker] = option.symbol

# ------------ Vol Surface Modeling ------------- #
    def fit_vol_surface(self, stock):
        """
        Fit a 2D cubic spline over (strike, DTE) -> IV for a given option chain.
        Stores the spline internally keyed by symbol.
        """
        if self.IsWarmingUp: return

        # Extract valid data points
        chain = self.OptionChain(self.option_symbols[stock])

        # Check if chain is empty
        if not chain: return

        # Get (Moneyness, DTE, IV) data points
        # Filter out contracts with no IV or less than 1 day to expiry
        contracts = [c for c in chain if c.ImpliedVolatility > 0 and c.UnderlyingLastPrice > 0]
        if len(contracts) < 5: return

        try:
            K = [c.Strike for c in contracts]
            S = [c.UnderlyingLastPrice for c in contracts]
            M = [k/s - 1 for k, s in zip(K, S)]  # Moneyness = (K/S) - 1
            DTE = [(c.Expiry.date() - self.Time.date()).days for c in contracts]
            IV = [c.ImpliedVolatility for c in contracts]

            # Fit 2D spline surface: IV = f(moneyness, DTE)
            spline = SmoothBivariateSpline(M, DTE, IV, kx=3, ky=3, s=1)
            self.spline_models[stock] = spline
            # if stock not in self.spline_history.keys():
            #     self.spline_history[stock] = deque(maxlen=20)
            # self.spline_history[stock].append(spline)
            self.log(f"{self.Time} Fitted spline for {stock}")
        except Exception as e:
            self.error(f"{self.Time} Spline error {stock}: {e}")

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
        for security in changes.RemovedSecurities:
            if security.symbol in self.option_symbols.keys():
                del self.option_symbols[security.symbol]
                self.log(f"{self.Time} [REMOVED] {security.symbol} from options universe")

        for security in changes.AddedSecurities:
            if security.symbol not in self.option_symbols.keys() and security.symbol in self.constituents:
                option = self.add_option(security.symbol, Resolution.DAILY)
                option.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-20, 20).Expiration(10, 45))
                self.option_symbols[security.symbol] = option.symbol
                self.log(f"{self.Time} [ADDED] {security.symbol} to options universe")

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
            if abs(net_delta) > 0.1 * position['qty'] * 100:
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
        Called 40 minutes before market close
        """
        if self.IsWarmingUp: return

        for symbol, position in list(self.positions.items()):
            call, put = position['call'], position['put']
            call_price, put_price = self.Securities[call.symbol].Price, self.Securities[put.symbol].Price
            if call_price is None or put_price is None:
                continue

            current_prem = call_price + put_price
            entry_prem = position['entry_premium']
            pnl = (current_prem - entry_prem) / entry_prem

            # Check stop loss
            if pnl < -self.stop_loss:
                self.Liquidate(call.symbol)
                self.Liquidate(put.symbol)
                if position.get('hedge'):
                    self.Liquidate(position['hedge'])
                del self.positions[symbol]
                self.Debug(f"{self.Time} [STOP LOSS] {symbol} stopped out at {pnl:.2%}")

            # Check take profit
            elif pnl > self.take_profit:
                self.Liquidate(call.symbol)
                self.Liquidate(put.symbol)
                if position.get('hedge'):
                    self.Liquidate(position['hedge'])
                del self.positions[symbol]
                self.Debug(f"{self.Time} [TAKE PROFIT] {symbol} taken at {pnl:.2%}")