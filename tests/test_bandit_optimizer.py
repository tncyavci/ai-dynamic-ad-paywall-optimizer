import pytest
import numpy as np
from engine.bandit_optimizer import LinUCBContextualBandit
from engine.reward_evaluator import MultiObjectiveRewardEvaluator

def test_linucb_bandit():
    bandit = LinUCBContextualBandit(num_actions=4, feature_dim=5, alpha=0.5)
    features = np.array([0.5, 0.2, 0.3, 0.0, 0.7])
    
    action = bandit.select_action(features)
    assert 0 <= action < 4
    
    bandit.update(features, action, reward=2.5)
    weights = bandit.get_action_weights()
    assert len(weights) == 4

def test_reward_evaluator():
    evaluator = MultiObjectiveRewardEvaluator(churn_penalty_usd=1.50)
    
    r1 = evaluator.calculate_reward(revenue_usd=2.99, churned=False)
    assert r1 == 2.99
    
    r2 = evaluator.calculate_reward(revenue_usd=0.05, churned=True)
    assert r2 == 0.05 - 1.50
