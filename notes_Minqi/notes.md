action_dim
|Move type|	Count|
|-----|------|
|Pass	|1|
|Singles/pairs/triples/bombs for ranks 3–A, 2 (13 ranks × 4 counts)|	52
|Single SJ, single BJ (jokers can't pair)	|2
|Straights (lengths 5–12, starting ranks 3–10)	|36
|Rocket (SJ + BJ)	|1
|Total	|92


obs_dim
|Component	|Size|
|-----|------|
|Current player's hand (card counts)	|15|
|Last move (card array)	|15|
|Current player indicator	|1|
|Move history (last 10 moves × 16)	|160|
|Total	|191|




Adam optimizer?
- optim.Adam


