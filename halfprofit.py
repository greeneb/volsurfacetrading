# region imports
from AlgorithmImports import *
from scipy.interpolate import SmoothBivariateSpline
from collections import deque
from sklearn.decomposition import PCA
from datetime import timedelta
import numpy as np
import math
import random
# endregion

class SentimentVolTrading(QCAlgorithm):

# ----------------- Initialize ------------------ #
    def initialize(self):
        # --------------- Params ---------------- #
        etf = "OEF"
        self.MAX_NAMES              = 30
        self.MAX_TRADES             = 10 # 5
        self.SENT_WEIGHT            = 2.0 / 8.0 # 1.0
        self.GAP_WEIGHT             = 3.0 / 8.0 # 1.0
        self.VOL_WEIGHT             = 3.0 / 8.0 # 1.0
        self.ENTRY_THRESH           = 2.0 # 1.5 # 1.0
        self.EXTREME_SENT           = 4.0 # 1.5
        self.STOP_LOSS              = 0.3 # 0.7
        self.TAKE_PROFIT            = 0.5 # 1.0
        self.DELTA_HEDGE_THRESH     = 0.1

        # ---------------- Setup ---------------- #
        #self.set_start_date(2018, 1, 1)
        self.set_start_date(2020, 2, 1)
        self.set_end_date(2020, 5, 1) # TODO: CHANGE, JUST FOR TESTING/COMPUTATIONAL PURPOSES
        #self.set_end_date(2022, 1, 1)
        self.set_cash(10_000_000)
        self.set_warm_up(30)
        self.warmed = False
        self.slice = None
        
        # ------------- Containers -------------- #
        self.constituents           = []
        self.filtered               = []
        self.brain_universe_data    = {}
        self.spline_models          = {}
        self.spline_history         = {}
        self.pca_history            = {}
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
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(10,  0), self.refresh_data)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(10, 30), self.trade)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(12,  0), self.stop_take)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(3,  20), self.stop_take)
        self.schedule.On(self.DateRules.EveryDay(), self.TimeRules.at(3,  30), self.delta_hedge)

        # --------------- Stats ----------------- #
        self.maxDrawdown = 0
        self.peakValue = 0 # self.portfolio.total_portfolio_value

# -------------- Runtime Methods ---------------- #
    def on_data(self, data: Slice):
        self.slice = data
        # TODO: Fix this, want to trigger event on last day before warmup ends so can have data to trade on first day
        if self.IsWarmingUp and self.time >= self.start_date + timedelta(days=28):
            self.on_warmup_finished()

    def trade(self):
        """
        Execute trades based on the computed signals. Called 40 minutes after market open.
        """
        if self.IsWarmingUp: return

        # # sort symbols by composite signal descending
        # if [d for d in self.data.values() if d and d['composite_signal']]:
        #     max_sig = max([abs(d['composite_signal']) for d in self.data.values() if d and d['composite_signal']])
        #     self.log(f"{self.Time} [SIGNAL] max composite signal: {max_sig:.2f}")
        #     self.log(f"{self.Time} [SIGNAL] {len(self.data)} stocks with signals")
        # else:
        #     self.log(f"{self.Time} [SIGNAL] no signals")

        # ranked = sorted(
        #     [s for s in self.data if s in self.filtered and self.data[s] and self.data[s]['composite_signal']],
        #     key = lambda s: abs(self.data[s]['composite_signal']),
        #     reverse = True
        # )
        # self.log(f"{self.Time} [RANKED] {len(ranked)} stocks with signals, top 5: {[c.value for c in ranked[:5]]}")
        
        # to_trade = [s for s in ranked if abs(self.data[s]['composite_signal']) > self.ENTRY_THRESH][:self.MAX_TRADES]

        # exit unwanted
        # for sym, pos in list(self.positions.items()):
        #     if self.data[sym]['composite_signal'] is None or abs(self.data[sym]['composite_signal']) < self.ENTRY_THRESH:
        #         self.log(f"{self.Time} [EXIT] {sym} signal decay: {self.data[sym]['composite_signal']:.2f}")
        #         self.Liquidate(pos["call"])
        #         self.Liquidate(pos["put"])
        #         if pos["hedge"]:
        #             self.Liquidate(pos["hedge"])
        #         del self.positions[sym]

        # enter new positions
        for sym, pos in list(self.positions.items()):
            if sym not in self.filtered:
                self.log(f"{self.Time} [EXIT] {sym} signal decay: {self.data[sym]['composite_signal']:.2f}")
                self.Liquidate(pos["call"])
                self.Liquidate(pos["put"])
                if pos["hedge"]:
                    self.Liquidate(pos["hedge"])
                del self.positions[sym]
        for sym in self.filtered:
            if sym in self.positions: continue
            
            d = self.data[sym]

            use_strangle = False # TODO: abs(d['composite_signal']) > self.EXTREME_SENT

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
                self.market_order(call_ct.Symbol, qty)
                self.market_order(put_ct.Symbol, qty)
                self.log(f"{self.Time} [TRADE] Entering {sym} {'STRANGLE' if use_strangle else 'STRADDLE'} signal: {d['composite_signal']:.2f} qty: {qty} call: {call_ct.Strike} put: {put_ct.Strike}")
                self.debug(f"{self.Time} [TRADE] Entering {sym} {'STRANGLE' if use_strangle else 'STRADDLE'} signal: {d['composite_signal']:.2f} qty: {qty} call: {call_ct.Strike} put: {put_ct.Strike}")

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
    def refresh_data(self):
        """
        Called 30 minutes after market open to refresh data
        Populates self.data with relevant signals for each stock:
        - Sentiment 30 days indicator
        - Sentiment 7 days indicator
        - Sentiment momentum
        - Sentiment z-score
        - Sentiment momentum z-score
        - Predicted volatility
        - Realized volatility
        - Volatility risk premium z-score
        - level_change
        - skew_change
        - smile_change
        - Composite signal
        """
        if self.IsWarmingUp: return

        # Make sure all stocks have data entries
        for stock in self.constituents:
            if stock not in self.data:
                self.data[stock] = {
                    "sentiment_30": None,
                    "sentiment_7": None,
                    "sentiment_momentum": None,
                    "sentiment_z": None,
                    "sentiment_momentum_z": None,
                    "predicted_vol": None,
                    "realized_vol": None,
                    "vol_gap_z": None,
                    "composite_signal": None,
                    "level_change": None,
                    "skew_change": None,
                    "smile_change": None,
                    "rolling_level": None,
                    "level_z": None,
                    "skew_z": None,
                    "smile_z": None,
                    "rolling_level_z": None,
                }

        # Get sentiment data for all stocks
        # - sentiment_30 days indicator
        # - sentiment_7 days indicator
        # - sentiment momentum
        # - sentiment z-score
        # - sentiment momentum z-score
        sent_q = self.sentiment_data(self.constituents)

        # Fit vol surface for all stocks and get vol surface stats
        # Rolling averages stored in self.pca_history

        volfit = 0
        for stock in self.constituents:
            volfit += self.fit_vol_surface(stock)
            self.vol_surface_stats(stock)
        self.log(f"{self.Time} [VOLFIT] fitted vol surfaces for {volfit} stocks")

        # Compute PCA stats for vol surface history
        # - level_change
        # - skew_change
        # - smile_change
        level_q, skew_q, smile_q, rolling_level_q = self.vol_pca_stats(self.constituents)

        # Use fitted vol surface to get vol statistics
        # - predicted volatility
        # - realized volatility
        # - vol gap z-score
        gap_q = self.compute_vol_gap_and_zscores(self.constituents)
        self.log(f"{self.Time} [VOL] computed vol statistics for {len(self.constituents)} stocks")

        benchmark = self.composite(self.constituents, sent_q, level_q, skew_q, smile_q, rolling_level_q, gap_q)
        
        self.filtered = sorted([s for s in self.constituents if s in self.data \
            and self.data[s]['composite_signal'] and abs(self.data[s]['composite_signal']) > benchmark],
            key=lambda s: abs(self.data[s]['composite_signal']), reverse=True)[:self.MAX_NAMES]
        if len(self.filtered) > 0:
            self.log(f"{self.Time} [FILTERED] Got top {len(self.filtered)} stocks with composite signal, max: {self.data[self.filtered[0]]['composite_signal']:.2f}, cutoff: {self.data[self.filtered[-1]]['composite_signal']:.2f}")
        else:
            self.log(f"{self.Time} [FILTERED] No stocks with composite signal")

    def sentiment_data(self, stocks):
        """
        Gets relevant sentiment data for all stocks in the universe
        and stores it in self.data.
        - Sentiment 30 days indicator
        - Sentiment 7 days indicator
        - Sentiment momentum
        - Sentiment z-score
        - Sentiment momentum z-score
        """
        # Get sentiment data
        sent_30 = []
        sent_mom = []

        for stock in stocks:
            if stock not in self.brain_universe_data: continue
            sentiment_30 = self.brain_universe_data[stock].sentiment_30_days
            sentiment_7 = self.brain_universe_data[stock].sentiment_7_days
            if sentiment_30 is None or sentiment_7 is None: continue

            # Compute sentiment momentum
            sentiment_momentum = sentiment_7 - sentiment_30

            # Store data in self.data
            self.data[stock]['sentiment_30'] = sentiment_30
            self.data[stock]['sentiment_7'] = sentiment_7
            self.data[stock]['sentiment_momentum'] = sentiment_momentum
            
            # Stats stuff to return
            sent_30.append(sentiment_30)
            sent_mom.append(sentiment_momentum)
        
        # Compute mean and std for sentiment data
        if len(sent_30) > 0:
            sent_30 = np.array(sent_30)
            mu_S30, sigma_S30 = sent_30.mean(), sent_30.std()
        if len(sent_mom) > 0:
            sent_mom = np.array(sent_mom)
            mu_SM, sigma_SM = sent_mom.mean(), sent_mom.std()

        # Store z-scores in self.data
        for stock in stocks:
            if stock not in self.data: continue
            d = self.data[stock]
            if d['sentiment_30'] is None or d['sentiment_7'] is None or d['sentiment_momentum'] is None:
                continue
            # Compute z-scores
            zS30 = (d['sentiment_30'] - mu_S30) / sigma_S30 if sigma_S30 > 0 else 0
            zSM = (d['sentiment_momentum'] - mu_SM) / sigma_SM if sigma_SM > 0 else 0
            d['sentiment_z'] = zS30
            d['sentiment_momentum_z'] = zSM
        self.log(f"{self.Time} [SENTIMENT] computed z-scores for {len(stocks)} stocks")
        self.log(f"{self.Time} [SENTIMENT] mean: {mu_S30:.2f}, std: {sigma_S30:.2f}")

        sent_thresh = 0.75
        sent_q = 0

        if len(sent_30) > 0:
            sent_q = np.quantile(np.array(sent_30), sent_thresh)
        
        return sent_q

    def compute_vol_gap_and_zscores(self, stocks, lookback=10):
        """
        for each symbol in current universe, compute predicted IV30, realized vol,
        and standardize the vol-gap across symbols
        """
        if self.IsWarmingUp: return None
        raw_gaps = {}
        history = self.History(stocks, lookback+1, Resolution.Daily)
        history = history['close'].unstack(level=1).fillna(method='ffill').dropna()
        for stock in stocks:
            hist = history.xs(stock)
            self.predicted_volatility(stock)
            self.realized_volatility(stock, hist, lookback)
            if self.data[stock]['predicted_vol'] is None or self.data[stock]['realized_vol'] is None:
                continue
            # TODO: filter out extraneous ginormous predicted IVs
            raw_gaps[stock] = self.data[stock]['predicted_vol'] - self.data[stock]['realized_vol']

        if not raw_gaps:
            return None

        # compute universe-wide mean and std
        gaps = np.array(list(raw_gaps.values()))
        mu_G, sigma_G = gaps.mean(), gaps.std()

        # store z-scores back in self.signals
        for stock, gap in raw_gaps.items():
            zG = (gap - mu_G) / sigma_G if sigma_G > 0 else 0
            self.data[stock]['vol_gap_z'] = zG
        self.log(f"{self.Time} [VRP] computed volatility risk premium for {len(raw_gaps)} stocks")
        self.log(f"{self.Time} [VRP] mean: {mu_G:.2f}, std: {sigma_G:.2f}")

        gap_thresh = 0.75
        gap_q = 0

        if len(gaps) > 0:
            gap_q = np.quantile(np.abs(np.array(gaps)), gap_thresh)
        
        return gap_q

    def predicted_volatility(self, stock, dte=30):
        """
        Returns the ATM implied volatility for the given stock at `dte` days to expiration,
        using the previously fitted spline surface.
        TODO: incorporate sentiment into prediction???
        """
        if self.IsWarmingUp: return
        spline = self.spline_models.get(stock)
        if spline is None:
            return
        self.data[stock]['predicted_vol'] = float(spline.ev(0.0, dte))
     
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
        self.data[stock]['realized_vol'] = np.sqrt((252.0 / lookback) * np.sum(log_ret.tail(lookback)**2))

    def vol_pca_stats(self, stocks):
        """
        Computes PCA-based stats for the vol surface history of all stocks.
        """
        raw_levels = {}
        raw_skews = {}
        raw_smiles = {}
        raw_rolling_levels = {}

        for stock in stocks:
            if stock not in self.pca_history.keys(): continue
            self.data[stock]['level_change'] = self.pca_history[stock]['level_change'][0]
            self.data[stock]['skew_change'] = self.pca_history[stock]['skew_change'][0]
            self.data[stock]['smile_change'] = self.pca_history[stock]['smile_change'][0]
            self.data[stock]['rolling_level'] = sum(list(self.pca_history[stock]['level_change'])) / len(self.pca_history[stock]['level_change'])

            raw_levels[stock] = self.data[stock]['level_change']
            raw_skews[stock] = self.data[stock]['skew_change']
            raw_smiles[stock] = self.data[stock]['smile_change']
            raw_rolling_levels[stock] = self.data[stock]['rolling_level']

        levels = np.array(list(raw_levels.values()))
        mu_L, sigma_L = levels.mean(), levels.std()
        for stock, level in raw_levels.items():
            self.data[stock]['level_z'] = (level - mu_L) / sigma_L if sigma_L > 0 else 0

        skews = np.array(list(raw_skews.values()))
        mu_S, sigma_S = skews.mean(), skews.std()
        for stock, skew in raw_skews.items():
            self.data[stock]['skew_z'] = (skew - mu_S) / sigma_S if sigma_S > 0 else 0

        smiles = np.array(list(raw_smiles.values()))
        mu_M, sigma_M = smiles.mean(), smiles.std()
        for stock, smile in raw_smiles.items():
            self.data[stock]['smile_z'] = (smile - mu_M) / sigma_M if sigma_M > 0 else 0

        rolling_levels = np.array(list(raw_rolling_levels.values()))
        mu_RL, sigma_RL = rolling_levels.mean(), rolling_levels.std()
        for stock, rolling_level in raw_rolling_levels.items():
            self.data[stock]['rolling_level_z'] = (rolling_level - mu_RL) / sigma_RL if sigma_RL > 0 else 0
        
        # Quantile thresholds based on research
        # level_thresh = 0.5173
        # rolling_thresh = 0.6205
        # smile_thresh = 0.6808
        # skew_thresh = 0.6255

        level_q, skew_q, smile_q, rolling_level_q = 0, 0, 0, 0
        # if levels: 
        #     level_q = np.quantile(np.abs(np.array(levels)), level_thresh)
        # if skews:
        #     skew_q = np.quantile(np.abs(np.array(skews)), skew_thresh)
        # if smiles:
        #     smile_q = np.quantile(np.abs(np.array(smiles)), smile_thresh)
        # if rolling_levels:
        #     rolling_level_q = np.quantile(np.abs(np.array(rolling_levels)), rolling_thresh)

        return level_q, skew_q, smile_q, rolling_level_q

    def composite(self, stocks, sent_q, level_q, skew_q, smile_q, rolling_level_q, gap_q):
        """
        Compute composite signal for all stocks in the universe
        using standardized sentiment and vol stats.
        """
        if self.IsWarmingUp: return None

        # Composite signal based off of vol surface stats
        # If all of vol surfac stats are above respective quantile thresholds,
        # Then avg of abs will be greater than vol_surface_benchmark
        # if not all([level_q, skew_q, smile_q, rolling_level_q, sent_q, gap_q]):
        #     return 100
        # vol_surface_benchmark = .25 * (level_q + skew_q + smile_q + rolling_level_q)

        # benchmark = sent_q * self.SENT_WEIGHT + gap_q * self.GAP_WEIGHT  + vol_surface_benchmark * self.VOL_WEIGHT
        # self.log(f"{self.Time} [COMPOSITE] benchmark: {benchmark:.2f}, sent_q: {sent_q:.2f}, gap_q: {gap_q:.2f}, vol_surface_benchmark: {vol_surface_benchmark:.2f}")

        # for stock in stocks:
        #     if not all([self.data[stock]['level_change'], self.data[stock]['skew_change'], self.data[stock]['smile_change'], 
        #                 self.data[stock]['rolling_level'], self.data[stock]['sentiment_z'], self.data[stock]['vol_gap_z']]):
        #         continue
        #     vol_stats = .25 * (self.data[stock]['level_change'] + self.data[stock]['skew_change'] + self.data[stock]['smile_change'] + self.data[stock]['rolling_level'])
        #     self.data[stock]['composite_signal'] = self.data[stock]['sentiment_z'] * self.SENT_WEIGHT + self.data[stock]['vol_gap_z'] * self.GAP_WEIGHT + vol_stats * self.VOL_WEIGHT
        
        # Signal: sum(z-scores * weights)
        for stock in stocks:
            if not all([self.data[stock]['level_z'], self.data[stock]['skew_z'], self.data[stock]['smile_z'], 
                        self.data[stock]['rolling_level_z'], self.data[stock]['sentiment_z'], self.data[stock]['vol_gap_z']]):
                continue
            self.data[stock]['composite_signal'] = self.data[stock]['sentiment_z'] * self.SENT_WEIGHT + self.data[stock]['vol_gap_z'] * self.GAP_WEIGHT + \
                0.25 * (self.data[stock]['level_z'] + self.data[stock]['skew_z'] + self.data[stock]['smile_z'] + self.data[stock]['rolling_level_z']) * self.VOL_WEIGHT

        #return benchmark
        return 1.5*(self.SENT_WEIGHT + self.GAP_WEIGHT + self.VOL_WEIGHT) # TODO: remove this, just for testing purposes

    def compute_sentiment_and_composite(self, stocks):
        """
        Standardize sentiment data across universe and compute entry signal
        """
        if self.IsWarmingUp: return
        # gather all momentums
        momentums = [d['sentiment_momentum'] for stock, d in self.data.items() if d and d['sentiment_momentum'] and stock in stocks]
        if not momentums: return
        
        # compute mean and std
        momentums = np.array(momentums)
        mu_S, sigma_S = momentums.mean(), momentums.std()
        composite_count = 0

        for stock, d in self.data.items():
            if stock not in stocks:
                continue
            if d is None or d['sentiment_momentum'] is None or d['vol_gap_z'] is None:
                continue
            # compute z-score
            zS = (d['sentiment_momentum'] - mu_S) / sigma_S if sigma_S > 0 else 0
            d['sentiment_z'] = zS
            # compute composite signal
            composite_signal = (self.SENT_WEIGHT * zS) + (self.GAP_WEIGHT * d['vol_gap_z'])
            d['composite_signal'] = composite_signal
            composite_count += 1
        self.log(f"{self.Time} [COMPOSITE] computed composite signals for {composite_count} stocks")
        self.log(f"{self.Time} [SENTIMENT] mean: {mu_S:.2f}, std: {sigma_S:.2f}")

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
            if stock not in self.spline_history.keys():
                self.spline_history[stock] = deque(maxlen=5)
            self.spline_history[stock].append(spline)
            return 1 # for counting purposes
            # self.log(f"{self.Time} Fitted spline for {stock}")
        except Exception as e:
            self.error(f"{self.Time} Spline error {stock}: {e}")
            return 0 # for counting purposes

    def vol_surface_stats(self, stock, dte=30):
        mon = np.linspace(-0.25, 0.25, 11)
        if not self.spline_models or stock not in self.spline_models.keys(): return
        iv_surface_history = [[s.ev(m, dte) for m in mon] for s in list(self.spline_history[stock])[-5:]]
        try:
            pca = PCA(n_components=3)
            pca.fit(iv_surface_history)
            pc_now = pca.transform([iv_surface_history[-1]])[0]
            pc_prev = pca.transform([iv_surface_history[-2]])[0]
            pca_level_change = pc_now[0] - pc_prev[0]
            pca_skew_change = pc_now[1] - pc_prev[1]
            pca_smile_change = pc_now[2] - pc_prev[2]
        except: return
        
        if stock not in self.pca_history.keys():
            self.pca_history[stock] = {
                "level_change": deque(maxlen=5),
                "skew_change": deque(maxlen=5),
                "smile_change": deque(maxlen=5)
            }
        self.pca_history[stock]['level_change'].append(pca_level_change)
        self.pca_history[stock]['skew_change'].append(pca_skew_change)
        self.pca_history[stock]['smile_change'].append(pca_smile_change)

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
                option.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-20, 20).Expiration(10, 45))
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
                option.SetFilter(lambda u: u.IncludeWeeklys().Strikes(-20, 20).Expiration(10, 45))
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
            if abs(net_delta) > self.DELTA_HEDGE_THRESH * position['qty'] * 100:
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

            if symbol not in self.data:
                self.Liquidate(call.symbol)
                self.Liquidate(put.symbol)
            d = self.data[symbol]

            multiplier = 1.0
            if abs(d['composite_signal']) > 2.0:
                multiplier = 1.2
            elif 1.5 < abs(d['composite_signal']) <= 2.0:
                multiplier = 1.0
            else:
                multiplier = 0.8
            
            stop = self.STOP_LOSS / multiplier
            take = self.TAKE_PROFIT * multiplier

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