import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple

@dataclass
class PlayerContext:
    """Represents real-time user session context features."""
    loss_streak: int
    level_number: int
    time_in_session_min: float
    has_purchased_before: int  # 0 or 1
    payer_intent_score: float  # 0.0 to 1.0

    def to_feature_vector(self) -> np.ndarray:
        """Converts context into a 5-dimensional normalized feature vector."""
        return np.array([
            min(self.loss_streak / 5.0, 1.0),
            min(self.level_number / 100.0, 1.0),
            min(self.time_in_session_min / 60.0, 1.0),
            float(self.has_purchased_before),
            self.payer_intent_score
        ], dtype=np.float64)


class GameSessionSimulator:
    """
    Simulates realistic mobile player behavior and reactions to AI actions.
    Actions:
      0: NO_ACTION
      1: SHOW_INTERSTITIAL_AD
      2: SHOW_REWARD_VIDEO_AD
      3: SHOW_PAYWALL_OFFER
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def generate_random_context(self) -> PlayerContext:
        """Generates a synthetic player session context."""
        return PlayerContext(
            loss_streak=int(self.rng.integers(0, 6)),
            level_number=int(self.rng.integers(1, 100)),
            time_in_session_min=float(self.rng.uniform(1.0, 45.0)),
            has_purchased_before=int(self.rng.choice([0, 1], p=[0.85, 0.15])),
            payer_intent_score=float(self.rng.uniform(0.1, 0.95))
        )

    def simulate_action_outcome(self, context: PlayerContext, action: int) -> Tuple[float, bool]:
        """
        Simulates outcome of an action on a given player context.
        Returns: (revenue_generated_$, player_churned_bool)
        """
        revenue = 0.0
        churn = False

        if action == 0:  # NO_ACTION
            # Base churn risk
            churn = bool(self.rng.random() < 0.02)
            revenue = 0.0

        elif action == 1:  # SHOW_INTERSTITIAL_AD
            revenue = 0.02  # $0.02 eCPM revenue
            # High churn risk if player is already frustrated by loss streak
            churn_prob = 0.05 + (0.15 if context.loss_streak >= 3 else 0.0)
            churn = bool(self.rng.random() < churn_prob)

        elif action == 2:  # SHOW_REWARD_VIDEO_AD
            revenue = 0.05  # $0.05 eCPM reward video revenue
            # Low churn risk because player gets a hint/extra moves
            churn_prob = 0.02
            churn = bool(self.rng.random() < churn_prob)

        elif action == 3:  # SHOW_PAYWALL_OFFER
            # Conversion probability increases with intent score and previous purchase
            conv_prob = 0.02 + 0.15 * context.payer_intent_score + (0.10 if context.has_purchased_before else 0.0)
            if self.rng.random() < conv_prob:
                revenue = 2.99  # $2.99 IAP purchase
            
            # Annoyance churn risk if low intent
            churn_prob = 0.08 if context.payer_intent_score < 0.4 else 0.02
            churn = bool(self.rng.random() < churn_prob)

        return revenue, churn
