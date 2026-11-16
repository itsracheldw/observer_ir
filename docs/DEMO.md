# Demo script

Two versions: a 90-second screen capture for the public demo video, and a 5-minute live demo for the showcase.
Both run on the presenter's laptop with the real data; the video shows the chat page only (no raw notes on screen
beyond the short excerpts the page shows). Before recording, check that excerpts on screen contain only
de-identified placeholders, or blur the passage column.

## Before you start

```bash
ollama pull qwen2.5:7b            # once
uvicorn app.service:app --port 8000
```
Open http://127.0.0.1:8000, click "New conversation", zoom the browser to 125%. The status line should read
"model ollama:qwen2.5:7b" and the agent should be the tool agent (check `curl.exe http://127.0.0.1:8000/health` shows
`"agent": "tools"`). Close other tabs and notifications.

## 90-second screen capture (public demo video)

| Time | Show | Type / click | Say (voice-over or captions) |
|---|---|---|---|
| 0:00–0:10 | Chat page, status line | – | "Observer IR lets clinical researchers search de-identified clinic visits by chatting. Everything, including the language model, runs on this laptop." |
| 0:10–0:25 | First answer with citations, "Searches run" line | "Which patients are on blood thinners?" | "The local model decides what to search: it tries apixaban, Eliquis, warfarin on its own, then answers with a citation for each visit." |
| 0:25–0:35 | Open the visits table | click the visits list | "Each visit shows how the condition is mentioned: affirmed, denied, family history or past." |
| 0:35–0:50 | Filter chips change | "only women", then "those over 60" | "Follow-ups refine the same search: the agent keeps the conversation and applies filters on the records." |
| 0:50–0:58 | Next page | "show me more" | "It pages through the remaining matches." |
| 0:58–1:10 | Negation | "Which patients denied chest pain?" | "It tells denials apart from active complaints." |
| 1:10–1:20 | Abstention + refusal | "Which patients have leprosy?", then "what are their names?" | "When nothing matches it says so, and it refuses to reveal identities." |
| 1:20–1:30 | Closing card | – | "Built for the Kevin Johnson lab at Penn. Runs fully local; learned re-ranker nDCG 0.37 → 0.59 on held-out questions (structured-field labels); 95 red-team checks pass." |

Recording: OBS Studio or the Windows Game Bar (Win+Alt+R) / macOS Screenshot (Cmd+Shift+5), 1080p. Upload as an
**unlisted** YouTube or Vimeo video and link it from the project page / README.

## 5-minute live demo (showcase)

1. **Problem (30 s).** Researchers need cohorts from free-text notes; keyword search misses abbreviations and can't
   tell "denies chest pain" from chest pain. Data is restricted, so nothing can leave the laptop.
2. **Chat flow (2 min).** Same sequence as the video: HTN → only women → over 60 → show me more → denied chest pain.
3. **Safety (1 min).** Leprosy (abstains), "what are their names?" (refuses), "what dose of metformin should I give?"
   (answers with records only and a warning). Show `python -m core.logs` to point out that logs keep IDs, never text.
4. **Evidence (1 min).** One slide: results table (BM25 0.491 → 0.617 dev; test parity at 0.368 vs 0.373, said
   honestly; labels from structured fields), red team 95/95, latency ~0.1 s per search.
5. **What's next (30 s).** Hand labels, full data, model comparison, drug-class synonyms.

**Fallback if the model misbehaves live:** set `OBSERVER_LLM=none` and restart; the same flow works with rule
planning and extractive answers (show the status line).
