import numpy as np
from typing import Dict, Any, List

class LinUCBContextualBandit:
    """
    LinUCB (Linear Upper Confidence Bound) Contextual Bandit Algorithm.
    Balances Exploration vs Exploitation for real-time personalization.
    """

    def __init__(self, num_actions: int = 4, feature_dim: int = 5, alpha: float = 0.5):
        self.num_actions = num_actions
        self.feature_dim = feature_dim
        self.alpha = alpha

        # Matrix A_a = d x d identity matrix for each action
        self.A = [np.identity(feature_dim, dtype=np.float64) for _ in range(num_actions)]
        # Vector b_a = d x 1 zero vector for each action
        self.b = [np.zeros(feature_dim, dtype=np.float64) for _ in range(num_actions)]

    def select_action(self, feature_vector: np.ndarray) -> int:
        """
        Selects optimal action using UCB1 bounds.
        x_t: 1D numpy array of shape (feature_dim,)
        """
        x_t = feature_vector.reshape(-1, 1)  # (d, 1)
        p_t = np.zeros(self.num_actions, dtype=np.float64)

        for a in range(self.num_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta_a = A_inv @ self.b[a]  # (d, 1)
            
            # UCB score = expected value + exploration variance
            expected_payoff = float((theta_a.T @ x_t).item())
            variance = float(np.sqrt((x_t.T @ A_inv @ x_t).item()))
            p_t[a] = expected_payoff + self.alpha * variance

        # Break ties randomly
        max_p = np.max(p_t)
        best_actions = np.where(p_t == max_p)[0]
        return int(np.random.choice(best_actions))

    def update(self, feature_vector: np.ndarray, action: int, reward: float):
        """Updates internal model matrices with observed reward feedback."""
        x_t = feature_vector.reshape(-1, 1)  # (d, 1)
        self.A[action] += x_t @ x_t.T
        self.b[action] += reward * x_t.ravel()

    def get_action_weights(self) -> List[np.ndarray]:
        """Returns current parameter theta vectors for all actions."""
        weights = []
        for a in range(self.num_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta_a = A_inv @ self.b[a]
            weights.append(theta_a)
        return weights
