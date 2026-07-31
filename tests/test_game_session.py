import pytest
import numpy as np
from simulator.game_session import PlayerContext, GameSessionSimulator

def test_player_context_features():
    ctx = PlayerContext(loss_streak=3, level_number=50, time_in_session_min=30.0, has_purchased_before=1, payer_intent_score=0.8)
    vec = ctx.to_feature_vector()
    
    assert vec.shape == (5,)
    assert 0.0 <= vec[0] <= 1.0
    assert vec[3] == 1.0

def test_simulator_outcomes():
    sim = GameSessionSimulator(seed=42)
    ctx = sim.generate_random_context()
    
    rev, churn = sim.simulate_action_outcome(ctx, action=1)
    assert isinstance(rev, float)
    assert isinstance(churn, bool)
