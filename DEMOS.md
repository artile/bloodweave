# What makes a Bloodweave demo worth showing?

Open [the playground](demos/index.html) and switch from **Panic** to **Harm**. Follow the person who wrote “No rush.” Every screen replays a saved inference on fictional text. Run `build/bloodweave --demos cuda > demos/runs.js` to regenerate the recordings with the local checkpoint and cuBLAS.

## Hyperslice Jr

I started with complaints, apartment ads, proverbs, debate speeches, lost property, an outage, a dive log, restaurant menus, patch notes, mystery clues, job postings, film spoilers, receipts, and support tickets. The interesting question was what someone could discover in a few seconds. Here are the cuts, strongest first. Heads consistently increase the risk of a dull demo.

| Slice label | Heads label: ho hum | Tails label: WOAH! WHAT?! AWESOME | Heads examples | Tails examples |
| --- | --- | --- | --- | --- |
| Reversal | Obvious winner | Winner becomes loser | Rank complaints by urgency | Keep every word fixed; change panic to harm |
| Deception | Words give it away | Familiar words lead you astray | Match identical product names | Two red notebooks in four languages; only one holds music |
| Participation | Watch the result | Commit to a guess first | Print pairs and confidence | Pick the missing renter before the model reveals its answer |
| Context | One grouping forever | Same items, different groups | Sort pets by species | Every pet changes partners when the rule becomes activity |
| Missing evidence | Forced match | A defensible blank | Nearest apartment by rent | Reveal the near-match with the wrong bedroom count |
| Structure | One comparison | A whole pattern emerges | Two similar sentences | Select a speaker to see allies, opponents and a bystander |
| Distance | Surface resemblance | Hidden analogy | Match two spellings of a word | Match hatchlings to a bonus that hasn't arrived |
| Accountability | Only a perfect example | A visible failure you can explain | Show a sorted timeline | Catch a diver showing a pearl before surfacing |
| Direction | Unlabeled similarity | Cause and effect can be reversed | Show related outage notes | Inspect both directions of the freezer circuit and watch weak links fall away |
| Stakes | Arbitrary ordering | A different next action | Rank emails by length | Decide whether to fix a logo or stop duplicate charges |

## Shortlist

| Ho hum | WOAH! WHAT?! AWESOME | Status |
| --- | --- | --- |
| Sort customer tickets | **Panic vs. harm**: follow a complaint from first to last | Playable |
| Translate lost-property labels | **Lost in translation**: match the owner to the object despite a near-twin | Playable |
| Find the closest apartment | **The missing listing**: find the renter with no exact match | Playable |
| Classify a sentence as positive | **The council**: discover agreement hidden inside a double negative | Playable |
| Group animals | **Switch partners**: redraw the pairs without rewriting the sentences | Playable |
| Search a proverb list | **Secret twins**: find advice in disguise | Playable |
| Print an ordered story | **The pearl**: beat the model at a six-event timeline | Playable |
| Label outage reports | **The blackout**: check whether the model finds the causal chain or chases a decoy | Playable |
| Sort bug reports by date | Find three seemingly unrelated failures caused by a clock rolling past midnight | Idea |
| Match menu keywords | Guess which dishes are the same recipe after the restaurant renames everything | Idea |
| Match job titles | Recover the person who quietly did every task after the team changed every title | Idea |
| Order scenes by timestamp | Rank how badly each line spoils a mystery before and after revealing the culprit | Idea |
| Tag identical receipts | Find a purchase split across two stores and surface the missing refund | Idea |
| Summarize patch notes | Pair promises with evidence in the release notes and leave unfulfilled promises visible | Idea |
| Rank items by popularity | Find a rock-paper-scissors cycle where every proposed winner loses a head-to-head match | Idea |
| Score fictional alibis | Change one train time and see which two witness statements can no longer both be true | Idea |

The scores describe model judgments. A high score can be wrong. The human answer keys for the challenges live in the viewer, separate from the text passed to Blood. The recordings include every pair, including weak predictions and mistakes.
