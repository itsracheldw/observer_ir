# App demo (S4, made-up data)

`app_demo_S4.mp4` (about 25 s) and the screenshots show the search app with S4, the hybrid model, as the
default. It runs on the synthetic test fixtures with fake models (`make app-fixtures`), so no record text
appears and the rankings mean nothing. The page says so in its yellow banner.

| File | Shows |
|---|---|
| `1_results_S4.png` | A plain-words query ranked by S4: every visit, likeliest first, with the passage that matched |
| `2_visit.png` | One visit opened: its note, transcript, structured fields, surveys and labs, as the models read them |
| `3_cohort_saved.png` | Two visits selected and saved as a cohort |
| `4_cohort_edit.png` | The cohort opened for editing: rename, add a visit by ID, remove |
| `5_shorthand.png` | A shorthand query ("pt denies cp") |

For the final deck (slide 24), record the same path with `make app` on the real data, on approved storage, and
keep record text off screen (or blur it). The masterplan's privacy rule applies to the video too.
