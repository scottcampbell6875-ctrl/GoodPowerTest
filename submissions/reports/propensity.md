# Propensity sensitivity

This is not the shipped score and it is not a causal effect. The roster mean remains the decision score. Weights are cross-fit inside message groups, then clipped.

Messenger inverse weights: effective sample size 27618 of 28800 exposures, clip 3.64 to 7.14.
Call-to-action inverse weights: effective sample size 25461 of 28800 exposures, clip 3.14 to 10.00.

Balance on the messenger weights:
- institutional_trust: messenger mean range 0.264 before weights, 0.073 after.
- peer_influence: messenger mean range 0.276 before weights, 0.073 after.
- cost_sensitivity: messenger mean range 0.066 before weights, 0.009 after.

Practice picks from the shipped roster model: A MSG-B69C, A+B MSG-D03E, ALL MSG-D03E.
Practice picks from the unweighted segment-level text model: A MSG-D03E, A+B MSG-D03E, ALL MSG-D03E.
Practice picks from the messenger-reweighted segment-level text model: A MSG-D03E, A+B MSG-D03E, ALL MSG-D03E.

The reweighted segment model changes the practice pick for A relative to the shipped roster ranking. The submission keeps the roster pick.
It also agrees with the unweighted segment model on every practice target.
