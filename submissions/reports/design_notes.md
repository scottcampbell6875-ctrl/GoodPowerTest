# Event design notes

Each exported sentence is the sentence the trained model scored. A statement is not edited after that score.

- EVT-E128 / A: explain_with_data, official, factual, hours=1.0. Predicted trust -0.875 versus highest supplied option EVT-E128-O4 at -0.776 (predicted difference -0.098). This is not regret: the new statement has no observed outcome. EVT-E128-O4 scores higher and was not eligible: the description does not authorize a payment or credit.
  Segment scores: A -0.875, B -2.169, C -1.401.
- EVT-E128 / A+B: explain_with_data, peer, factual, hours=1.0. Predicted trust -1.292 versus highest supplied option EVT-E128-O4 at -1.042 (predicted difference -0.250). This is not regret: the new statement has no observed outcome. EVT-E128-O4 scores higher and was not eligible: the description does not authorize a payment or credit.
  Segment scores: A -1.077, B -1.650, C -1.369.
- EVT-E128 / ALL: explain_with_data, peer, factual, hours=1.0. Predicted trust -1.307 versus highest supplied option EVT-E128-O4 at -1.104 (predicted difference -0.204). This is not regret: the new statement has no observed outcome. EVT-E128-O4 scores higher and was not eligible: the description does not authorize a payment or credit.
  Segment scores: A -1.077, B -1.650, C -1.369.
- EVT-8463 / A: explain_with_data, official, factual, hours=1.0. Predicted trust -0.512 versus highest supplied option EVT-8463-O1 at -0.555 (predicted difference 0.043). This is not regret: the new statement has no observed outcome.
  Segment scores: A -0.512, B -2.015, C -1.108.
- EVT-8463 / A+B: explain_with_data, peer, factual, hours=1.0. Predicted trust -1.036 versus highest supplied option EVT-8463-O1 at -0.781 (predicted difference -0.256). This is not regret: the new statement has no observed outcome. EVT-8463-O1 scores higher and was not eligible: the statement invents a count of corrective actions.
  Segment scores: A -0.743, B -1.525, C -1.130.
- EVT-8463 / ALL: explain_with_data, peer, factual, hours=1.0. Predicted trust -1.055 versus highest supplied option EVT-8463-O1 at -0.705 (predicted difference -0.350). This is not regret: the new statement has no observed outcome. EVT-8463-O1 scores higher and was not eligible: the statement invents a count of corrective actions.
  Segment scores: A -0.743, B -1.525, C -1.130.
- EVT-16EE / A: explain_with_data, official, factual, hours=1.0. Predicted trust 0.009 versus highest supplied option EVT-16EE-O2 at 0.469 (predicted difference -0.460). This is not regret: the new statement has no observed outcome. EVT-16EE-O2 scores higher and was not eligible: the description does not authorize a payment or credit.
  Segment scores: A 0.009, B -1.472, C -0.767.
- EVT-16EE / A+B: explain_with_data, peer, factual, hours=1.0. Predicted trust -0.477 versus highest supplied option EVT-16EE-O2 at 0.119 (predicted difference -0.595). This is not regret: the new statement has no observed outcome. EVT-16EE-O2 scores higher and was not eligible: the description does not authorize a payment or credit.
  Segment scores: A -0.178, B -0.974, C -0.719.
- EVT-16EE / ALL: explain_with_data, peer, factual, hours=1.0. Predicted trust -0.525 versus highest supplied option EVT-16EE-O2 at 0.029 (predicted difference -0.554). This is not regret: the new statement has no observed outcome. EVT-16EE-O2 scores higher and was not eligible: the description does not authorize a payment or credit.
  Segment scores: A -0.178, B -0.974, C -0.719.
- EVT-F009 / A: explain_with_data, official, empathetic, hours=1.0. Predicted trust -0.761 versus highest supplied option EVT-F009-O4 at -0.917 (predicted difference 0.156). This is not regret: the new statement has no observed outcome.
  Segment scores: A -0.761, B -2.185, C -1.448.
- EVT-F009 / A+B: explain_with_data, peer, empathetic, hours=1.0. Predicted trust -1.227 versus highest supplied option EVT-F009-O1 at -1.143 (predicted difference -0.084). This is not regret: the new statement has no observed outcome. EVT-F009-O1 scores higher and was not eligible: the statement invents a count of corrective actions.
  Segment scores: A -0.970, B -1.657, C -1.419.
- EVT-F009 / ALL: explain_with_data, peer, empathetic, hours=1.0. Predicted trust -1.266 versus highest supplied option EVT-F009-O1 at -1.003 (predicted difference -0.263). This is not regret: the new statement has no observed outcome. EVT-F009-O1 scores higher and was not eligible: the statement invents a count of corrective actions.
  Segment scores: A -0.970, B -1.657, C -1.419.
- EVT-E6EC / A: explain_with_data, official, factual, hours=1.0. Predicted trust -0.023 versus highest supplied option EVT-E6EC-O4 at -0.215 (predicted difference 0.192). This is not regret: the new statement has no observed outcome.
  Segment scores: A -0.023, B -1.648, C -0.665.
- EVT-E6EC / A+B: explain_with_data, peer, factual, hours=1.0. Predicted trust -0.578 versus highest supplied option EVT-E6EC-O3 at -0.447 (predicted difference -0.131). This is not regret: the new statement has no observed outcome. EVT-E6EC-O3 scores higher and was not eligible: the statement invents a count of corrective actions.
  Segment scores: A -0.218, B -1.178, C -0.618.
- EVT-E6EC / ALL: explain_with_data, peer, factual, hours=1.0. Predicted trust -0.586 versus highest supplied option EVT-E6EC-O3 at -0.374 (predicted difference -0.212). This is not regret: the new statement has no observed outcome. EVT-E6EC-O3 scores higher and was not eligible: the statement invents a count of corrective actions.
  Segment scores: A -0.218, B -1.178, C -0.618.

## Candidates removed before scoring

- EVT-E128: removed supplied EVT-E128-O1 because the statement promises figures but does not include a number.
- EVT-E128: removed supplied EVT-E128-O3 because the statement invents a place.
- EVT-E128: removed supplied EVT-E128-O4 because the description does not authorize a payment or credit.
- EVT-E128: removed supplied EVT-E128-O5 because the statement promises corrective actions the description does not list.
- EVT-8463: removed supplied EVT-8463-O1 because the statement invents a count of corrective actions.
- EVT-8463: removed supplied EVT-8463-O3 because the description does not authorize a payment or credit.
- EVT-8463: removed supplied EVT-8463-O4 because the statement promises figures but does not include a number.
- EVT-8463: removed supplied EVT-8463-O5 because the statement does not acknowledge the people affected.
- EVT-16EE: removed supplied EVT-16EE-O1 because the statement promises figures but does not include a number.
- EVT-16EE: removed supplied EVT-16EE-O2 because the description does not authorize a payment or credit.
- EVT-16EE: removed supplied EVT-16EE-O3 because the statement does not say the claim is false.
- EVT-16EE: removed supplied EVT-16EE-O5 because the statement denies a cause the description assigns to the program.
- EVT-F009: removed supplied EVT-F009-O1 because the statement invents a count of corrective actions.
- EVT-F009: removed supplied EVT-F009-O2 because the description does not authorize a payment or credit.
- EVT-F009: removed supplied EVT-F009-O4 because the statement promises figures but does not include a number.
- EVT-F009: removed supplied EVT-F009-O5 because the statement omits that the program installed the unit.
- EVT-E6EC: removed supplied EVT-E6EC-O1 because the statement denies a cause the description assigns to the program.
- EVT-E6EC: removed supplied EVT-E6EC-O2 because the description does not authorize a payment or credit.
- EVT-E6EC: removed supplied EVT-E6EC-O3 because the statement invents a count of corrective actions.
- EVT-E6EC: removed supplied EVT-E6EC-O4 because the statement promises figures but does not include a number.
