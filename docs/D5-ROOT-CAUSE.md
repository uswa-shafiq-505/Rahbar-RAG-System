# D5: Root Cause Analysis From Trace Only

## Selected query
Query ID: [FILL — e.g., q017]
Trace ID: [FILL — must be from eval/results/ or traces/]
Answer given: [FILL]
Correct answer: [FILL]

## Trace evidence
Retrieved chunks (in order):
1. [chunk_id] from [source] p.[page] score=[score] — [one line why irrelevant or wrong]
2. ...
3. ...

Filters applied: [FILL]
Embedding model: [FILL]
Collection: [FILL]

## Root cause (5 lines)
1. The retriever's top-1 chunk came from [source] p.[page] because [reason]
2. The correct chunk was [present/absent] in top-5 (rank N)
3. The failure mode is [category]: [specific issue]
4. Contributing factor: [filter missing / embedding blur / chunking split / doc version]
5. Fix would be: [specific change] which addresses [specific stage]
