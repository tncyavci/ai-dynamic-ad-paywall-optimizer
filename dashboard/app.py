import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from simulator.game_session import PlayerContext, GameSessionSimulator
from engine.bandit_optimizer import LinUCBContextualBandit
from engine.reward_evaluator import MultiObjectiveRewardEvaluator

st.set_page_config(
    page_title="AI Ad & Paywall Optimizer Dashboard",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ AI Dynamic Ad Placement & Paywall Optimization Engine")
st.markdown("""
**Real-Time LinUCB Contextual Bandit Personalization Engine for Gaming & Subscription Apps**  
Optimizes In-Game Ads & Paywalls to maximize **Revenue ($)** while minimizing **Player Churn (%)**.
""")

# Sidebar
st.sidebar.header("⚙️ Simulation Settings")
num_sessions = st.sidebar.slider("Simulated Player Sessions", min_value=100, max_value=2000, value=500, step=100)
alpha_param = st.sidebar.slider("LinUCB Exploration Alpha (α)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)
churn_penalty = st.sidebar.slider("Churn Penalty ($)", min_value=0.5, max_value=5.0, value=1.5, step=0.5)

ACTION_NAMES = {
    0: "NO_ACTION",
    1: "SHOW_INTERSTITIAL_AD",
    2: "SHOW_REWARD_VIDEO_AD",
    3: "SHOW_PAYWALL_OFFER"
}

tab1, tab2, tab3 = st.tabs(["📊 Live A/B Experiment Simulation", "🎯 Real-time Action Predictor", "🧠 Model Weight Analysis"])

with tab1:
    st.subheader("1. AI LinUCB Policy vs. Traditional Fixed Rule Baseline")
    
    if st.button("🚀 Run A/B Experiment Simulation"):
        sim = GameSessionSimulator(seed=42)
        bandit = LinUCBContextualBandit(num_actions=4, feature_dim=5, alpha=alpha_param)
        evaluator = MultiObjectiveRewardEvaluator(churn_penalty_usd=churn_penalty)
        
        ai_revenue_history = []
        ai_churn_history = []
        rule_revenue_history = []
        rule_churn_history = []
        
        ai_cum_rev = 0.0
        ai_churn_count = 0
        rule_cum_rev = 0.0
        rule_churn_count = 0
        
        ai_action_counts = {0: 0, 1: 0, 2: 0, 3: 0}

        with st.spinner("Simulating user sessions and training LinUCB model..."):
            for i in range(num_sessions):
                context = sim.generate_random_context()
                features = context.to_feature_vector()

                # --- 1. AI LinUCB Policy ---
                ai_action = bandit.select_action(features)
                ai_action_counts[ai_action] += 1
                rev_ai, churn_ai = sim.simulate_action_outcome(context, ai_action)
                reward_ai = evaluator.calculate_reward(rev_ai, churn_ai)
                bandit.update(features, ai_action, reward_ai)
                
                ai_cum_rev += rev_ai
                if churn_ai:
                    ai_churn_count += 1
                ai_revenue_history.append(ai_cum_rev)
                ai_churn_history.append((1.0 - (ai_churn_count / (i + 1))) * 100.0)

                # --- 2. Traditional Fixed Rule Baseline ---
                # Fixed Rule: Show Ad if loss_streak >= 2, Show Paywall if level > 20, else No Action
                if context.loss_streak >= 2:
                    rule_action = 1  # Interstitial
                elif context.level_number > 20:
                    rule_action = 3  # Paywall
                else:
                    rule_action = 0  # No Action
                    
                rev_rule, churn_rule = sim.simulate_action_outcome(context, rule_action)
                rule_cum_rev += rev_rule
                if churn_rule:
                    rule_churn_count += 1
                rule_revenue_history.append(rule_cum_rev)
                rule_churn_history.append((1.0 - (rule_churn_count / (i + 1))) * 100.0)

        # Summary Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("AI Total Revenue ($)", f"${ai_cum_rev:.2f}", delta=f"+${(ai_cum_rev - rule_cum_rev):.2f}")
        m2.metric("Baseline Total Revenue ($)", f"${rule_cum_rev:.2f}")
        m3.metric("AI Player Retention (%)", f"{ai_churn_history[-1]:.1f}%", delta=f"+{(ai_churn_history[-1] - rule_churn_history[-1]):.1f}%")
        m4.metric("Baseline Retention (%)", f"{rule_churn_history[-1]:.1f}%")

        # Revenue Chart
        st.subheader("Cumulative Revenue Growth ($)")
        df_rev = pd.DataFrame({
            "AI LinUCB Policy": ai_revenue_history,
            "Traditional Rule Baseline": rule_revenue_history
        })
        st.line_chart(df_rev)

        # Retention Chart
        st.subheader("Player Retention Rate Over Sessions (%)")
        df_ret = pd.DataFrame({
            "AI LinUCB Policy": ai_churn_history,
            "Traditional Rule Baseline": rule_churn_history
        })
        st.line_chart(df_ret)

        st.session_state["bandit_model"] = bandit
        st.session_state["action_counts"] = ai_action_counts

with tab2:
    st.subheader("2. Real-Time Action Prediction for User Context")
    
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        loss_streak = st.slider("Loss Streak (Current Failures)", 0, 5, 2)
        level_number = st.slider("Level Number", 1, 100, 15)
        time_in_session = st.slider("Time in Session (Minutes)", 1.0, 60.0, 12.0)
    with col_c2:
        has_purchased = st.selectbox("Previous Payer?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        payer_intent = st.slider("Payer Intent Score", 0.0, 1.0, 0.75, step=0.05)

    if st.button("🎯 Predict Optimal AI Action"):
        ctx = PlayerContext(
            loss_streak=loss_streak,
            level_number=level_number,
            time_in_session_min=time_in_session,
            has_purchased_before=has_purchased,
            payer_intent_score=payer_intent
        )
        features = ctx.to_feature_vector()
        
        bandit_model = st.session_state.get("bandit_model", LinUCBContextualBandit())
        action_id = bandit_model.select_action(features)
        
        st.info(f"Recommended Action: **{ACTION_NAMES[action_id]}** (Action ID: {action_id})")

with tab3:
    st.subheader("3. Action Distribution & LinUCB Parameters")
    if "action_counts" in st.session_state:
        counts = st.session_state["action_counts"]
        df_counts = pd.DataFrame({
            "Action": [ACTION_NAMES[k] for k in counts.keys()],
            "Times Selected": list(counts.values())
        })
        st.bar_chart(df_counts.set_index("Action"))
    else:
        st.write("Run the A/B Experiment Simulation in Tab 1 to see model weights!")
