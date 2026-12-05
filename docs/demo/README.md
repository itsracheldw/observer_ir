# App demo (S4, made-up data)

`app_demo_S4.mp4` and the screenshots show the search app with S4, the hybrid model, as the default. It runs on the
synthetic test fixtures with fake models (`make app-fixtures`), so no record text appears and the rankings mean
nothing; the page says so in its yellow banner.

| File | Shows |
|---|---|
| `0_home.png` | The start page: question box, example questions, model picker (S4 default), cohorts |
| `1_results.png` | A plain-words question ranked by S4: every visit, likeliest first, with the passage that matched |
| `2_followup.png` | A follow-up question ("alcohol use") searched within the first question's top visits; each card shows its rank for both questions |
| `3_insights.png` | Insights: charts of the top results (diagnoses, medications, visits over time, lab tests, vitals, sources, survey answers) |
| `4_visit.png` | One visit opened: its note, transcript, structured fields, surveys and labs, as the models read them |

For the final deck (slide 24), record the same path with `make app` on the real data, on approved storage, and
keep record text off screen (or blur it). The masterplan's privacy rule applies to the video too.
