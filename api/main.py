from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
from simulator.game_session import PlayerContext
from engine.bandit_optimizer import LinUCBContextualBandit
from engine.reward_evaluator import MultiObjectiveRewardEvaluator

app = FastAPI(
    title="AI Dynamic Ad & Paywall Optimization API",
    description="Contextual Bandit Real-Time Personalization API for Mobile Games & Subscription Apps",
    version="1.0.0"
)

# Global Bandit Instance
bandit = LinUCBContextualBandit(num_actions=4, feature_dim=5, alpha=0.5)
evaluator = MultiObjectiveRewardEvaluator(churn_penalty_usd=1.50)

ACTION_NAMES = {
    0: "NO_ACTION",
    1: "SHOW_INTERSTITIAL_AD",
    2: "SHOW_REWARD_VIDEO_AD",
    3: "SHOW_PAYWALL_OFFER"
}

class PredictRequest(BaseModel):
    loss_streak: int = Field(..., ge=0, le=10, json_schema_extra={"example": 2})
    level_number: int = Field(..., ge=1, le=500, json_schema_extra={"example": 15})
    time_in_session_min: float = Field(..., ge=0.0, le=300.0, json_schema_extra={"example": 12.5})
    has_purchased_before: int = Field(..., ge=0, le=1, json_schema_extra={"example": 0})
    payer_intent_score: float = Field(..., ge=0.0, le=1.0, json_schema_extra={"example": 0.75})

class PredictResponse(BaseModel):
    action_id: int
    action_name: str
    feature_vector: list

class FeedbackRequest(BaseModel):
    loss_streak: int
    level_number: int
    time_in_session_min: float
    has_purchased_before: int
    payer_intent_score: float
    action_id: int
    revenue_usd: float
    player_churned: bool

@app.get("/")
def read_root():
    return {"message": "AI Dynamic Ad & Paywall Optimizer API is Running"}

@app.post("/predict-action", response_model=PredictResponse)
def predict_action(req: PredictRequest):
    context = PlayerContext(
        loss_streak=req.loss_streak,
        level_number=req.level_number,
        time_in_session_min=req.time_in_session_min,
        has_purchased_before=req.has_purchased_before,
        payer_intent_score=req.payer_intent_score
    )
    features = context.to_feature_vector()
    action_id = bandit.select_action(features)
    
    return PredictResponse(
        action_id=action_id,
        action_name=ACTION_NAMES[action_id],
        feature_vector=features.tolist()
    )

@app.post("/log-reward")
def log_reward(req: FeedbackRequest):
    context = PlayerContext(
        loss_streak=req.loss_streak,
        level_number=req.level_number,
        time_in_session_min=req.time_in_session_min,
        has_purchased_before=req.has_purchased_before,
        payer_intent_score=req.payer_intent_score
    )
    features = context.to_feature_vector()
    net_reward = evaluator.calculate_reward(req.revenue_usd, req.player_churned)
    bandit.update(features, req.action_id, net_reward)
    
    return {
        "status": "success",
        "net_reward": net_reward,
        "revenue_usd": req.revenue_usd,
        "player_churned": req.player_churned
    }
