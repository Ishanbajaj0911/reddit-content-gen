# Generation engine evaluation (best of 3 drafts, Short (15-40 words))

20 prompts per model, each a (subreddit, topic) pair a user would type. topic_keywords = literal keyword overlap >= 50%; topic_judge = general model rates relevance >= 7/10; style_match = classifier trained on real comments picks the intended subreddit.

| model                                               | topic_keywords   | topic_judge   | length_in_range   | style_match   | rejected   |   sec_per_request |
|:----------------------------------------------------|:-----------------|:--------------|:------------------|:--------------|:-----------|------------------:|
| General model + real examples (best topic accuracy) | 95%              | 95%           | 100%              | 45%           | 0%         |               3.6 |
| Fine-tuned Reddit model (most authentic voice)      | 80%              | 100%          | 95%               | 55%           | 0%         |              24.7 |


## Samples: General model + real examples (best topic accuracy)

- **r/AskReddit**, topic "the weirdest thing a coworker has ever done" (topic match 100%, 35 words): When my coworker started wearing giant foam fingers at meetings for no reason. It's like she thought we were all part of an art installation that wasn't until someone asked where they got them from.
- **r/AskReddit**, topic "a food you refuse to eat" (topic match 100%, 30 words): I refuse to eat anything with bones because it just feels like I'm having a tiny surgery every time I swallow. My stomach makes noises that sound exactly like bone-breaking.
- **r/AmItheAsshole**, topic "my roommate keeps eating my food" (topic match 100%, 37 words): My roommate keeping eating my food is annoying but not NT if you share dishes? Or YTA for hoarding snacks and stealing from your own kitchen? I guess it depends on how we agreed to split groceries.
- **r/relationship_advice**, topic "my partner forgot our anniversary" (topic match 100%, 30 words): My partner forgetting our anniversary is basically proof he doesn't value us at all and I guess that's just what happens when people stop caring about their own lives too?
- **r/gaming**, topic "a game that aged badly" (topic match 100%, 24 words): A game that aged badly is when your friends are still talking about it years later but nobody wants to actually play it anymore.
- **r/gaming**, topic "loot boxes in full-price games" (topic match 100%, 24 words): Loot boxes in full-price games are basically just asking for your wallet after you've already paid them. Pure gold mine scammy vibes all around.
- **r/nba**, topic "the best player this season" (topic match 100%, 22 words): The best player this season is clearly Luka but honestly nobody cares since we all have our pick of trade targets anyway.
- **r/soccer**, topic "a referee decision that ruined the match" (topic match 100%, 27 words): A refereee decision that ruined the match is exactly why I stopped trusting VAR when it flips the script on drama. Just sad for everyone involved though.

## Samples: Fine-tuned Reddit model (most authentic voice)

- **r/AskReddit**, topic "the weirdest thing a coworker has ever done" (topic match 100%, 51 words): the weirdest thing a coworker has ever done. I was sitting next to them one time while they were working on something for work...and after a couple hours of talking, I figured it out, and they had to explain what the project was all about, like how it's an app that.
- **r/AskReddit**, topic "a food you refuse to eat" (topic match 100%, 23 words): I refuse to eat any kind of meat. I hate it. My wife has to deal with me eating non-meat stuff for dinner.
- **r/AmItheAsshole**, topic "my roommate keeps eating my food" (topic match 100%, 18 words): My roommate constantly eats my food and never gives me anything back. It’s just so rude of her.
- **r/relationship_advice**, topic "my partner forgot our anniversary" (topic match 100%, 33 words): my partner forgot our anniversary. We've been together for over 8 years and this is probably my first time having anything go wrong that I couldn't fix it myself. What should I do?
- **r/gaming**, topic "a game that aged badly" (topic match 90%, 44 words): I'm guessing it's because of how much of their history they had to leave behind that made it so great. A good game is not just about having something "old" in them, but also having a lot to work with on a new platform.
- **r/gaming**, topic "loot boxes in full-price games" (topic match 100%, 13 words): loot boxes in full price games is the worst part of gaming today
- **r/nba**, topic "the best player this season" (topic match 100%, 17 words): The best players of all time are going to be those who were not born last year...
- **r/soccer**, topic "a referee decision that ruined the match" (topic match 100%, 22 words): a referee decision that ruined the match. I'm going to go for "that was probably the most stupid decision of my career