from equity_engine import EquityDecisionEngine, EngineConfig

engine = EquityDecisionEngine(EngineConfig(simulations=5000, max_time_sec=0.25))

decision = engine.decide(
    hole_cards=["Ah", "Kh"],
    community_cards=[],      # ["7c","8d","Jc"] for flop, etc.
    num_opponents=1,
    pot_size=100.0,
    to_call=100.0,
    min_raise=40.0,
    max_raise=300.0,
    effective_stack=300.0,
)

print("Decision:", decision)
