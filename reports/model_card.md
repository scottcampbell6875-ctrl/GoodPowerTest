# Model card

Message scores ship with `nn_blend`. nn_blend regret 0.1080 is lower than the best single model (lgbm at 0.2484) on held-out support_change.

Event scores ship with `nn_blend`. nn_blend regret 0.0231 is lower than the best single model (ridge at 0.0282) on held-out trust_change.

The shipped score for a segment is the mean prediction across every labeled resident in that segment. Regret is how much worse the picked item is than the true best item on held-out content (0 is a perfect pick).

Early stopping inside the neural net uses a random slice of the training fold only. The test messages and events stay out of that slice.

Stacking is linear, and the reported ensemble numbers use a nested split. For each outer test fold, the stacking weights are fit on an inner grouped cross-validation of the outer training groups only. The outer test content is not in those base-model fits and is not in the weight fit. The weights are then applied to base predictions from models trained on the whole outer training slice. Because the meta-model is linear, the mean of stacked person-level predictions equals the meta-model applied to the mean base predictions. The nonnegative blend uses weights that sum to one and are fit on the same inner predictions. The deployed weights are fit the same way on all training groups, and the base models used for scoring are then refit on all training rows. Text width, the ridge penalty, and the SVD size are chosen on grouped folds of each outer training slice. A blend ships only when its regret is strictly lower than every single model, including the segment-level ridge and the historical segment mean. The profile rubric and the local instruction-model baseline are comparisons. They are not eligible to ship.

message shipped-model regret bootstrap (content groups, 200 draws): mean 0.128, 95% interval 0.068 to 0.215.
event shipped-model regret bootstrap (content groups, 200 draws): mean 0.022, 95% interval 0.010 to 0.039.

model,domain,outcome,segment,level,spearman,top1,regret,rmse,mae,r2,roc_auc,pr_auc,log_loss,ece,precision,recall,f1,threshold
lgbm,event,support_change,A,decision,0.7699999999999999,0.7,0.0316427603858312,,,,,,,,,,,
lgbm,event,support_change,A+B,decision,0.7249999999999999,0.475,0.0556290357589284,,,,,,,,,,,
lgbm,event,support_change,ALL,decision,0.7449999999999999,0.525,0.0632272718637904,,,,,,,,,,,
lgbm,event,support_change,B,decision,0.74,0.575,0.0997823357082023,,,,,,,,,,,
lgbm,event,support_change,C,decision,0.7449999999999999,0.65,0.0895098009767592,,,,,,,,,,,
llm,event,support_change,A,decision,0.4108918191914503,0.375,0.17093477741259858,,,,,,,,,,,
llm,event,support_change,A+B,decision,0.43478613902147956,0.4,0.1836634968319423,,,,,,,,,,,
llm,event,support_change,ALL,decision,0.5022221268097354,0.45,0.17221025752676325,,,,,,,,,,,
llm,event,support_change,B,decision,0.36460787599509104,0.425,0.25113743423873797,,,,,,,,,,,
llm,event,support_change,C,decision,0.5413968665541373,0.4,0.21869593436332718,,,,,,,,,,,
mlp,event,support_change,A,decision,0.82,0.75,0.0247972894673149,,,,,,,,,,,
mlp,event,support_change,A+B,decision,0.835,0.675,0.0312584369075929,,,,,,,,,,,
mlp,event,support_change,ALL,decision,0.8800000000000001,0.7,0.0201846198054367,,,,,,,,,,,
mlp,event,support_change,B,decision,0.7849999999999999,0.75,0.0512918199372375,,,,,,,,,,,
mlp,event,support_change,C,decision,0.76,0.775,0.0546910159365329,,,,,,,,,,,
nn_blend,event,support_change,A,decision,0.8949999999999999,0.775,0.013896647744909,,,,,,,,,,,
nn_blend,event,support_change,A+B,decision,0.86,0.725,0.0152208168248402,,,,,,,,,,,
nn_blend,event,support_change,ALL,decision,0.86,0.725,0.0145136088410188,,,,,,,,,,,
nn_blend,event,support_change,B,decision,0.8150000000000001,0.8,0.0390651478698839,,,,,,,,,,,
nn_blend,event,support_change,C,decision,0.845,0.85,0.0183703954027581,,,,,,,,,,,
profile,event,support_change,A,decision,0.7348683298050513,0.6,0.0968580039070311,,,,,,,,,,,
profile,event,support_change,A+B,decision,0.515,0.45,0.1021982005765341,,,,,,,,,,,
profile,event,support_change,ALL,decision,0.5341886116991581,0.4,0.1174219461713039,,,,,,,,,,,
profile,event,support_change,B,decision,0.3989875452182101,0.5,0.1897190112668027,,,,,,,,,,,
profile,event,support_change,C,decision,0.6139252713092609,0.525,0.1224452105679262,,,,,,,,,,,
ridge,event,support_change,A,decision,0.8899999999999999,0.775,0.013896647744909,,,,,,,,,,,
ridge,event,support_change,A+B,decision,0.8399999999999999,0.7,0.0154366412304045,,,,,,,,,,,
ridge,event,support_change,ALL,decision,0.85,0.7,0.0166929863330859,,,,,,,,,,,
ridge,event,support_change,B,decision,0.775,0.775,0.0515907918092779,,,,,,,,,,,
ridge,event,support_change,C,decision,0.8399999999999999,0.85,0.0183703954027581,,,,,,,,,,,
stack,event,support_change,A,decision,0.8899999999999999,0.775,0.013896647744909,,,,,,,,,,,
stack,event,support_change,A+B,decision,0.85,0.675,0.0223476181443392,,,,,,,,,,,
stack,event,support_change,ALL,decision,0.8800000000000001,0.75,0.0128389564026566,,,,,,,,,,,
stack,event,support_change,B,decision,0.805,0.8,0.04647904360059,,,,,,,,,,,
stack,event,support_change,C,decision,0.845,0.85,0.0183703954027581,,,,,,,,,,,
hist_mean,event,trust_change,A,decision,,0.275,0.6308483854703075,,,,,,,,,,,
hist_mean,event,trust_change,A+B,decision,,0.275,0.5364628272056946,,,,,,,,,,,
hist_mean,event,trust_change,ALL,decision,,0.3,0.5104718929536124,,,,,,,,,,,
hist_mean,event,trust_change,B,decision,,0.25,0.6782791037517422,,,,,,,,,,,
hist_mean,event,trust_change,C,decision,,0.275,0.6330409173612427,,,,,,,,,,,
lgbm,event,trust_change,A,decision,0.825,0.725,0.0803554889909079,,,,,,,,,,,
lgbm,event,trust_change,A+B,decision,0.74,0.55,0.1424814235459826,,,,,,,,,,,
lgbm,event,trust_change,ALL,decision,0.7699999999999999,0.575,0.15560586600415,,,,,,,,,,,
lgbm,event,trust_change,B,decision,0.7699999999999999,0.7,0.1240123944084233,,,,,,,,,,,
lgbm,event,trust_change,C,decision,0.85,0.8,0.0885975575067341,,,,,,,,,,,
llm,event,trust_change,A,decision,0.42715749437966366,0.375,0.43608505762178995,,,,,,,,,,,
llm,event,trust_change,A+B,decision,0.38814446010885534,0.3,0.40183027581222835,,,,,,,,,,,
llm,event,trust_change,ALL,decision,0.4257555686368309,0.375,0.35479287246643343,,,,,,,,,,,
llm,event,trust_change,B,decision,0.23218808644063604,0.3,0.5657147616233686,,,,,,,,,,,
llm,event,trust_change,C,decision,0.5265218876631399,0.35,0.40289218614903,,,,,,,,,,,
mlp,event,trust_change,A,decision,0.8899999999999999,0.85,0.0146902395054355,,,,,,,,,,,
mlp,event,trust_change,A+B,decision,0.8649999999999999,0.7,0.0498563858009858,,,,,,,,,,,
mlp,event,trust_change,ALL,decision,0.8799999999999999,0.8,0.0254896756710798,,,,,,,,,,,
mlp,event,trust_change,B,decision,0.8599999999999998,0.775,0.0634175409129326,,,,,,,,,,,
mlp,event,trust_change,C,decision,0.85,0.825,0.0311028148671211,,,,,,,,,,,
nn_blend,event,trust_change,A,decision,0.8899999999999999,0.9,0.0112257772807924,,,,,,,,,,,
nn_blend,event,trust_change,A+B,decision,0.89,0.75,0.0288897381142197,,,,,,,,,,,
nn_blend,event,trust_change,ALL,decision,0.905,0.8,0.0172739384791324,,,,,,,,,,,
nn_blend,event,trust_change,B,decision,0.8949999999999999,0.85,0.0366409813496119,,,,,,,,,,,
nn_blend,event,trust_change,C,decision,0.8699999999999999,0.875,0.02132211380892,,,,,,,,,,,
profile,event,trust_change,A,decision,0.6919626356546305,0.65,0.2153850046225319,,,,,,,,,,,
profile,event,trust_change,A+B,decision,0.61,0.525,0.2044597801259617,,,,,,,,,,,
profile,event,trust_change,ALL,decision,0.562094305849579,0.45,0.2090454306575851,,,,,,,,,,,
profile,event,trust_change,B,decision,0.5671637021355783,0.575,0.306204284873786,,,,,,,,,,,
profile,event,trust_change,C,decision,0.6515605026927345,0.625,0.1660880809335883,,,,,,,,,,,
ridge,event,trust_change,A,decision,0.8699999999999999,0.85,0.0286239632080717,,,,,,,,,,,
ridge,event,trust_change,A+B,decision,0.8749999999999998,0.775,0.0264809538591638,,,,,,,,,,,
ridge,event,trust_change,ALL,decision,0.9,0.825,0.0147950161679666,,,,,,,,,,,
ridge,event,trust_change,B,decision,0.8949999999999999,0.825,0.0397207432543738,,,,,,,,,,,
ridge,event,trust_change,C,decision,0.9,0.925,0.0162642248138571,,,,,,,,,,,
segment_ridge,event,trust_change,A,decision,0.6849999999999999,0.45,0.2584152163543046,,,,,,,,,,,
segment_ridge,event,trust_change,A+B,decision,0.8099999999999999,0.625,0.083172864470596,,,,,,,,,,,
segment_ridge,event,trust_change,ALL,decision,0.8600000000000001,0.75,0.0305862397985815,,,,,,,,,,,
segment_ridge,event,trust_change,B,decision,0.8349999999999997,0.675,0.0902278183181506,,,,,,,,,,,
segment_ridge,event,trust_change,C,decision,0.85,0.8,0.0467725025264827,,,,,,,,,,,
segment_ridge_weighted,event,trust_change,A,decision,0.78,0.575,0.1580653945497644,,,,,,,,,,,
segment_ridge_weighted,event,trust_change,A+B,decision,0.845,0.725,0.0601011921175814,,,,,,,,,,,
segment_ridge_weighted,event,trust_change,ALL,decision,0.8550000000000001,0.75,0.0300582541705715,,,,,,,,,,,
segment_ridge_weighted,event,trust_change,B,decision,0.7049999999999998,0.525,0.1959530617176789,,,,,,,,,,,
segment_ridge_weighted,event,trust_change,C,decision,0.76,0.65,0.136419263798491,,,,,,,,,,,
stack,event,trust_change,A,decision,0.8949999999999999,0.85,0.0177413001819504,,,,,,,,,,,
stack,event,trust_change,A+B,decision,0.9,0.775,0.0202314940145693,,,,,,,,,,,
stack,event,trust_change,ALL,decision,0.9,0.8,0.0172739384791324,,,,,,,,,,,
stack,event,trust_change,B,decision,0.8699999999999999,0.8,0.0522638637899395,,,,,,,,,,,
stack,event,trust_change,C,decision,0.875,0.875,0.02132211380892,,,,,,,,,,,
hist_mean,message,support_change,A,decision,,0.0,0.7791399853097201,,,,,,,,,,,
hist_mean,message,support_change,A+B,decision,,0.0,0.7853221737598377,,,,,,,,,,,
hist_mean,message,support_change,ALL,decision,,0.0,0.6348863256157053,,,,,,,,,,,
hist_mean,message,support_change,B,decision,,0.0,1.1708663763916018,,,,,,,,,,,
hist_mean,message,support_change,C,decision,,0.0,0.6795917000375757,,,,,,,,,,,
lgbm,message,support_change,A,decision,0.6180828066736401,0.4,0.2008918048370858,,,,,,,,,,,
lgbm,message,support_change,A+B,decision,0.6711561939063959,0.6,0.1251079670975687,,,,,,,,,,,
lgbm,message,support_change,ALL,decision,0.6855827414872051,0.4,0.1280325377923786,,,,,,,,,,,
lgbm,message,support_change,B,decision,0.5876695713138028,0.0,0.2609848604731343,,,,,,,,,,,
lgbm,message,support_change,C,decision,0.5663492732735309,0.6,0.2832424242424243,,,,,,,,,,,
llm,message,support_change,A,decision,0.10596981531520562,0.0,0.7672075494012918,,,,,,,,,,,
llm,message,support_change,A+B,decision,0.009738403954698998,0.0,0.5923561011962514,,,,,,,,,,,
llm,message,support_change,ALL,decision,0.05152460987101966,0.0,0.4917220324592253,,,,,,,,,,,
llm,message,support_change,B,decision,0.1441935393686385,0.0,0.7322386223233266,,,,,,,,,,,
llm,message,support_change,C,decision,0.1320937404639228,0.0,0.6068858176846346,,,,,,,,,,,
mlp,message,support_change,A,decision,0.6137834632146675,0.0,0.2668912321209228,,,,,,,,,,,
mlp,message,support_change,A+B,decision,0.6538328926216256,0.2,0.2046391384695005,,,,,,,,,,,
mlp,message,support_change,ALL,decision,0.6255972637647923,0.2,0.1493248591645299,,,,,,,,,,,
mlp,message,support_change,B,decision,0.7238121093615228,0.0,0.2704513635475942,,,,,,,,,,,
mlp,message,support_change,C,decision,0.6294244330167679,0.2,0.2328471348624276,,,,,,,,,,,
nn_blend,message,support_change,A,decision,0.7128503682235297,0.4,0.0978391501902337,,,,,,,,,,,
nn_blend,message,support_change,A+B,decision,0.7231844057012767,0.8,0.0336454897725337,,,,,,,,,,,
nn_blend,message,support_change,ALL,decision,0.7298958507806791,0.6,0.0466869326885659,,,,,,,,,,,
nn_blend,message,support_change,B,decision,0.6920014555642198,0.4,0.0507202112433364,,,,,,,,,,,
nn_blend,message,support_change,C,decision,0.5954101856156845,0.6,0.175370162468054,,,,,,,,,,,
profile,message,support_change,A,decision,0.5304734012065854,0.0,0.4447938632180596,,,,,,,,,,,
profile,message,support_change,A+B,decision,0.5288203688717973,0.0,0.601208741525932,,,,,,,,,,,
profile,message,support_change,ALL,decision,0.5631861951619317,0.2,0.226576558301874,,,,,,,,,,,
profile,message,support_change,B,decision,0.5957873376055212,0.4,0.276607688006753,,,,,,,,,,,
profile,message,support_change,C,decision,0.4430420183723486,0.4,0.2931181783410699,,,,,,,,,,,
ridge,message,support_change,A,decision,0.6839127978817517,0.4,0.2811269467129162,,,,,,,,,,,
ridge,message,support_change,A+B,decision,0.6923350457087768,0.4,0.0755357680136612,,,,,,,,,,,
ridge,message,support_change,ALL,decision,0.7209759901232203,0.4,0.0242787667548267,,,,,,,,,,,
ridge,message,support_change,B,decision,0.6228354150144951,0.4,0.2512381352161538,,,,,,,,,,,
ridge,message,support_change,C,decision,0.3988090566033204,0.4,0.2209895467362681,,,,,,,,,,,
segment_ridge,message,support_change,A,decision,0.2548563904133755,0.2,0.3261795520812882,,,,,,,,,,,
segment_ridge,message,support_change,A+B,decision,0.5015187391675251,0.6,0.1447051408720767,,,,,,,,,,,
segment_ridge,message,support_change,ALL,decision,0.6783947758071884,0.6,0.0731694991145232,,,,,,,,,,,
segment_ridge,message,support_change,B,decision,0.5744501152833076,0.6,0.2174883440716258,,,,,,,,,,,
segment_ridge,message,support_change,C,decision,0.4615532280522476,0.0,0.433475699082709,,,,,,,,,,,
segment_ridge_weighted,message,support_change,A,decision,0.4557075390377417,0.2,0.2446830755265592,,,,,,,,,,,
segment_ridge_weighted,message,support_change,A+B,decision,0.6252053482966712,0.6,0.1286891394255581,,,,,,,,,,,
segment_ridge_weighted,message,support_change,ALL,decision,0.6817910201316945,0.6,0.0735521227939096,,,,,,,,,,,
segment_ridge_weighted,message,support_change,B,decision,0.5292969561632864,0.2,0.3106064678054578,,,,,,,,,,,
segment_ridge_weighted,message,support_change,C,decision,0.1959994696487259,0.0,0.4994528232657155,,,,,,,,,,,
stack,message,support_change,A,decision,0.711248588468246,0.4,0.0978391501902337,,,,,,,,,,,
stack,message,support_change,A+B,decision,0.7231844057012767,0.8,0.0336454897725337,,,,,,,,,,,
stack,message,support_change,ALL,decision,0.728686051399594,0.6,0.0466869326885659,,,,,,,,,,,
stack,message,support_change,B,decision,0.6914675289791253,0.4,0.0507202112433364,,,,,,,,,,,
stack,message,support_change,C,decision,0.5954101856156845,0.6,0.175370162468054,,,,,,,,,,,
