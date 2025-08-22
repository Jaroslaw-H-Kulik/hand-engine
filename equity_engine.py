
"""
Equity-based Decision Engine using treys
----------------------------------------

A self-contained module you can import into your poker bot.
Requires: treys (pip install treys)

Usage example:
    from equity_engine import EquityDecisionEngine, EngineConfig

    engine = EquityDecisionEngine(EngineConfig())
    decision = engine.decide(
        hole_cards=["Ah", "Kh"],
        community_cards=[],
        num_opponents=1,
        pot_size=100.0,
        to_call=20.0,
        min_raise=40.0,
        max_raise=300.0,
        effective_stack=300.0,
    )
    print(decision)  # {'action': 'raise', 'amount': 80.0, 'equity': 0.66, ...}
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
import time
import random

from treys import Card, Deck, Evaluator


# ----------------------------
# Configuration
# ----------------------------
@dataclass
class EngineConfig:
    # Monte Carlo
    simulations: int = 5000              # total simulation deals (increase for more accuracy)
    max_time_sec: float = 0.25           # hard time budget; engine will stop when exceeded
    rng_seed: Optional[int] = None       # set for reproducibility

    # Strategy thresholds
    raise_margin: float = 0.12           # equity must beat (pot odds + margin) to raise
    call_margin: float = 0.0             # equity must beat (pot odds + margin) to call
    min_raise_mult: float = 2.5          # default raise sizing multiple of current bet
    pot_raise_cap_mult: float = 0.75     # cap default raise to 75% pot by default

    # Risk controls
    require_min_equity_to_continue: float = 0.05  # avoid continuing with trash equity
    debounce_sim_floor: int = 400        # ensure at least this many sims before acting

    # Convenience
    randomize_click: bool = True         # if you feed this to an executor, randomize slightly
    verbose: bool = False                # print debug info to logs


# ----------------------------
# Core Engine
# ----------------------------
class EquityDecisionEngine:
    def __init__(self, config: EngineConfig):
        self.cfg = config
        if self.cfg.rng_seed is not None:
            random.seed(self.cfg.rng_seed)

        self.evaluator = Evaluator()

    # ---- Public API ----
    def decide(
        self,
        hole_cards: List[str],
        community_cards: List[str],
        num_opponents: int,
        pot_size: float,
        to_call: float,
        min_raise: float,
        max_raise: float,
        effective_stack: float,
        street: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Return a decision dict:
        {
          'action': 'fold'|'call'|'raise',
          'amount': float or None,
          'equity': float,
          'pot_odds': float,
          'simulations': int,
          'elapsed_sec': float
        }
        """
        if street is None:
            street = self._infer_street(community_cards)

        # Compute pot odds for calling
        pot_odds = self._pot_odds(pot_size, to_call)

        # Estimate equity via Monte Carlo
        equity, sims_done, elapsed = self._estimate_equity_mc(
            hole_cards, community_cards, num_opponents
        )

        # Safety: if too few sims (time budget cut us off), be conservative
        if sims_done < self.cfg.debounce_sim_floor and equity < max(0.5, pot_odds + self.cfg.raise_margin):
            return self._result('fold', None, equity, pot_odds, sims_done, elapsed, reason="low_simulation_safety")

        # Basic continue-or-fold gate
        if equity < max(self.cfg.require_min_equity_to_continue, pot_odds - 0.03):
            return self._result('fold', None, equity, pot_odds, sims_done, elapsed, reason="equity_below_threshold")

        # Compare to thresholds
        if equity >= pot_odds + self.cfg.raise_margin:
            # choose a raise size
            amount = self._recommend_raise(
                pot_size=pot_size,
                to_call=to_call,
                min_raise=min_raise,
                max_raise=max_raise,
                effective_stack=effective_stack,
                equity=equity,
                street=street,
            )
            return self._result('raise', amount, equity, pot_odds, sims_done, elapsed)
        elif equity >= pot_odds + self.cfg.call_margin:
            return self._result('call', to_call, equity, pot_odds, sims_done, elapsed)
        else:
            return self._result('fold', None, equity, pot_odds, sims_done, elapsed)

    # ---- Monte Carlo Equity ----
    def _estimate_equity_mc(
        self,
        hole_cards: List[str],
        community_cards: List[str],
        num_opponents: int,
    ) -> Tuple[float, int, float]:
        """
        Returns (equity, simulations_completed, elapsed_seconds).
        Equity is computed as average share of the pot (ties split).
        """
        start = time.time()

        hero = [Card.new(c) for c in hole_cards]
        board_known = [Card.new(c) for c in community_cards if c]

        wins_share = 0.0
        sims = 0

        # Pre-build the list of known cards
        known = set(hero + board_known)

        while sims < self.cfg.simulations:
            # time budget check
            if (time.time() - start) >= self.cfg.max_time_sec and sims >= self.cfg.debounce_sim_floor:
                break

            deck = Deck()

            # Remove known cards
            deck.cards = [c for c in deck.cards if c not in known]

            # Deal villain hands
            villains = []
            for _ in range(num_opponents):
                v = [deck.draw(1)[0], deck.draw(1)[0]]
                villains.append(v)

            # Complete board
            board = list(board_known)
            remaining = 5 - len(board)
            if remaining > 0:
                board.extend(deck.draw(remaining))

            # Evaluate showdown
            hero_score = self.evaluator.evaluate(board, hero)
            all_scores = [('hero', hero_score)]
            for i, v in enumerate(villains):
                s = self.evaluator.evaluate(board, v)
                all_scores.append((f'v{i}', s))

            # Determine winners (lower score wins)
            min_score = min(s for _, s in all_scores)
            winners = [name for name, s in all_scores if s == min_score]

            # Hero's share
            if 'hero' in winners:
                share = 1.0 / len(winners)  # split pot among all tied winners
                wins_share += share

            sims += 1

        elapsed = time.time() - start
        equity = (wins_share / sims) if sims > 0 else 0.0
        return equity, sims, elapsed

    # ---- Sizing / Odds / Street helpers ----
    def _pot_odds(self, pot_size: float, to_call: float) -> float:
        if to_call <= 0:
            return 0.0
        return to_call / (pot_size + to_call)

    def _infer_street(self, community_cards: List[str]) -> str:
        n = len([c for c in community_cards if c])
        if n == 0:
            return 'preflop'
        elif n == 3:
            return 'flop'
        elif n == 4:
            return 'turn'
        else:
            return 'river'

    def _recommend_raise(
        self,
        pot_size: float,
        to_call: float,
        min_raise: float,
        max_raise: float,
        effective_stack: float,
        equity: float,
        street: str,
    ) -> float:
        """
        Simple, sane raise sizing heuristic with caps:
        - Preflop: 2.2–3.5x (default 2.5x of the bet to call)
        - Postflop: ~50–80% pot depending on equity and street
        Always clamps to [min_raise, max_raise, effective_stack].
        """
        # Base sizing
        if street == 'preflop':
            base = max(to_call * self.cfg.min_raise_mult, min_raise)
            target = min(base, pot_size * self.cfg.pot_raise_cap_mult + to_call)
        else:
            # Start from a fraction of the pot; scale with equity
            # equity 0.5 -> 50% pot, equity 0.8 -> 80% pot, etc.
            frac = min(0.8, max(0.4, equity))
            target = frac * pot_size + to_call

        # Clamp to max constraints
        amount = min(max(target, min_raise), max_raise, effective_stack)

        # Tiny randomization to avoid robotic behavior
        if self.cfg.randomize_click and amount > 0:
            jitter = amount * 0.02  # ±2%
            amount = max(min_raise, min(max_raise, amount + random.uniform(-jitter, jitter)))

        # Round to sane chip increment (e.g., 0.5 for live, 1.0 for most online cents)
        amount = self._round_bet(amount)
        return amount

    @staticmethod
    def _round_bet(x: float, increment: float = 1.0) -> float:
        return round(x / increment) * increment

    def _result(
        self,
        action: str,
        amount: Optional[float],
        equity: float,
        pot_odds: float,
        sims_done: int,
        elapsed: float,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        out = {
            'action': action,
            'amount': amount,
            'equity': round(float(equity), 4),
            'pot_odds': round(float(pot_odds), 4),
            'simulations': int(sims_done),
            'elapsed_sec': round(float(elapsed), 4),
        }
        if reason:
            out['reason'] = reason
        if self.cfg.verbose:
            print(out)
        return out


# ----------------------------
# Quick manual test
# ----------------------------
if __name__ == "__main__":
    cfg = EngineConfig(simulations=4000, max_time_sec=0.3, rng_seed=42, verbose=True)
    engine = EquityDecisionEngine(cfg)

    # Example: Ah Kh preflop heads-up, pot=100, to_call=20
    result = engine.decide(
        hole_cards=["Ah", "Kh"],
        community_cards=[],
        num_opponents=1,
        pot_size=100.0,
        to_call=20.0,
        min_raise=40.0,
        max_raise=300.0,
        effective_stack=300.0,
    )
    print("Decision:", result)
