# Drift report

| column | PSI | missing (ref) | missing (current) | drifted |
|---|---|---|---|---|
| weeks_of_cover | 1.2173 | 0.0000 | 0.0000 | yes |
| supplier_lead_time_days | 3.3172 | 0.0000 | 0.0000 | yes |
| orders_last_4w | 0.0037 | 0.0000 | 0.0000 | no |
| supplier_fill_rate | 3.7145 | 0.0310 | 0.1567 | yes |
| therapeutic_class | 0.0023 | 0.0000 | 0.0000 | no |

Weeks of cover and supplier lead time changed sharply, with PSI values of 1.2173 and 3.3172. Supplier fill rate also shifted sharply (PSI 3.7145), and its missing rate rose from 3.1% to 15.7%. Orders last 4 weeks and therapeutic class stayed close to their reference distributions. Together, these changes are consistent with a supply shock reducing stock cover and supplier reliability rather than a change in ordering volume or product mix. The service should use its rule-based fallback whenever inputs leave their training ranges, surface the drift for review, and keep monitoring before the model is trusted on the changed supply conditions.
