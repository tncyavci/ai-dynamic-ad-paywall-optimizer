class MultiObjectiveRewardEvaluator:
    """
    Evaluates multi-objective reward combining monetary revenue ($) and retention penalty ($).
    Reward = Revenue - (Churn_Penalty * Churn_Flag)
    """

    def __init__(self, churn_penalty_usd: float = 1.50):
        self.churn_penalty_usd = churn_penalty_usd

    def calculate_reward(self, revenue_usd: float, churned: bool) -> float:
        """Calculates scalar net utility reward."""
        penalty = self.churn_penalty_usd if churned else 0.0
        return revenue_usd - penalty
