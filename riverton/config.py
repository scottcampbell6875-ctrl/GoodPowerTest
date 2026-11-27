"""Decision constants. config/decision.yaml mirrors this file."""

SEED = 42
SEGMENTS = ("A", "B", "C")
TARGETS = ("A", "A+B", "ALL")

# Population shares: A 50%, B 30%, C 20%.
# A+B is renormalized over A and B only: 0.50/0.80 and 0.30/0.80.
WEIGHTS = {
    "A": {"A": 1.0, "B": 0.0, "C": 0.0},
    "A+B": {"A": 0.625, "B": 0.375, "C": 0.0},
    "ALL": {"A": 0.5, "B": 0.3, "C": 0.2},
}

HOURS = (1, 4, 12, 24, 48, 72)
FEATURE_VERSION = 2
ENSEMBLE_PROTOCOL = "nested"
N_SPLITS = 5
ENGAGED_THRESHOLD = 0.5

STRATEGIES = (
    "apologize_and_act",
    "explain_with_data",
    "compensate",
    "community_forum",
    "deflect",
    "no_comment",
)
MESSENGERS = ("expert", "peer", "official", "celebrity", "utility")
TONES = ("empathetic", "factual", "defensive")

MESSAGE_SHIP_OUTCOME = "support_change"
EVENT_SHIP_OUTCOME = "trust_change"
FAMILIES = ("ridge", "lgbm", "mlp", "stack", "profile")
TRAINED_FAMILIES = ("ridge", "lgbm", "mlp", "stack")
