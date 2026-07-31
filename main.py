import argparse
from simulator.game_session import GameSessionSimulator
from engine.bandit_optimizer import LinUCBContextualBandit
from engine.reward_evaluator import MultiObjectiveRewardEvaluator

def main():
    parser = argparse.ArgumentParser(description="AI Dynamic Ad & Paywall Optimizer CLI Runner")
    parser.add_argument("--sessions", type=int, default=500, help="Number of simulated player sessions")
    parser.add_argument("--alpha", type=float, default=0.5, help="LinUCB exploration alpha parameter")
    parser.add_argument("--churn-penalty", type=float, default=1.50, help="Dollar penalty for player churn")
    args = parser.parse_args()

    print("=" * 65)
    print("⚡ AI DYNAMIC AD PLACEMENT & PAYWALL OPTIMIZER (LinUCB BANDIT)")
    print("=" * 65)
    print(f"Config: {args.sessions} Sessions | Alpha: {args.alpha} | Churn Penalty: ${args.churn_penalty:.2f}\n")

    sim = GameSessionSimulator(seed=42)
    bandit = LinUCBContextualBandit(num_actions=4, feature_dim=5, alpha=args.alpha)
    evaluator = MultiObjectiveRewardEvaluator(churn_penalty_usd=args.churn_penalty)

    cum_rev_ai = 0.0
    churn_count_ai = 0
    cum_rev_rule = 0.0
    churn_count_rule = 0
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for i in range(args.sessions):
        ctx = sim.generate_random_context()
        features = ctx.to_feature_vector()

        # AI LinUCB Policy
        action_ai = bandit.select_action(features)
        action_counts[action_ai] += 1
        rev_ai, churn_ai = sim.simulate_action_outcome(ctx, action_ai)
        reward_ai = evaluator.calculate_reward(rev_ai, churn_ai)
        bandit.update(features, action_ai, reward_ai)
        
        cum_rev_ai += rev_ai
        if churn_ai:
            churn_count_ai += 1

        # Fixed Rule Baseline
        rule_action = 1 if ctx.loss_streak >= 2 else (3 if ctx.level_number > 20 else 0)
        rev_rule, churn_rule = sim.simulate_action_outcome(ctx, rule_action)
        cum_rev_rule += rev_rule
        if churn_rule:
            churn_count_rule += 1

    retention_ai = (1.0 - (churn_count_ai / args.sessions)) * 100.0
    retention_rule = (1.0 - (churn_count_rule / args.sessions)) * 100.0

    print("--- BENCHMARK RESULTS ---")
    print(f"  AI Policy Total Revenue ($):     ${cum_rev_ai:.2f}")
    print(f"  Baseline Rule Revenue ($):       ${cum_rev_rule:.2f}")
    print(f"  Revenue Lift ($):               +${(cum_rev_ai - cum_rev_rule):.2f}")
    print(f"  AI Player Retention (%):         {retention_ai:.1f}%")
    print(f"  Baseline Player Retention (%):   {retention_rule:.1f}%\n")

    print("--- ACTION DISTRIBUTION ---")
    action_names = ["NO_ACTION", "SHOW_INTERSTITIAL_AD", "SHOW_REWARD_VIDEO_AD", "SHOW_PAYWALL_OFFER"]
    for act_id, count in action_counts.items():
        print(f"  Action {act_id} ({action_names[act_id]}): {count} times ({(count/args.sessions)*100:.1f}%)")

    print("\n" + "=" * 65)
    print("✅ Simulation & Model Update Complete!")
    print("=" * 65)

if __name__ == "__main__":
    main()
