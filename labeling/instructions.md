You are labeling clinic visits for a retrieval study. You will get one visit's records (several tables as CSV, its
transcript) and a list of topics, each given by its clinical wording.

For every topic, decide whether this visit is relevant:

- 1 = the data clearly show a match;
- 0 = no match, or the data show the opposite;
- -1 = unsure. Use this rather than guessing.

Read carefully:

- Negation: a denied finding ("denies chest pain") is not a match for the finding itself; it is a match for a topic
  that asks about the denial.
- Who a mention applies to: a family member's history is not the patient's.
- Timing: past history and resolved problems differ from current ones.
- Wording: lay terms, abbreviations, shorthand and misspellings can name the same thing.
- A structured code alone is not enough when the topic asks about what was said in the visit.

Answer with one JSON object mapping every topic ID to 1, 0 or -1, and nothing else.
