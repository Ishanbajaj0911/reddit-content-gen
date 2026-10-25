# Dataset profile

- rows: 1,000,000
- columns: ['subreddit', 'body', 'controversiality', 'score']
- nulls: {'subreddit': 0, 'body': 0, 'controversiality': 0, 'score': 0}
- duplicate bodies: 28,271
- subreddits: 40

## Comment length (words)

|       |   0.05 |   0.25 |   0.5 |   0.75 |   0.9 |   0.95 |   0.99 |
|:------|-------:|-------:|------:|-------:|------:|-------:|-------:|
| words |      4 |      8 |    15 |     32 |    66 |     96 |    204 |

- mean words: 29.1, mean chars: 166.3
- share under 10 words: 31.6%
- share over 100 words: 4.7%

## Noise markers (share of comments)

|                     |   share |
|:--------------------|--------:|
| has_url             |  0.0395 |
| mentions_user       |  0.0144 |
| mentions_subreddit  |  0.0173 |
| starts_with_quote   |  0.0202 |
| markdown_formatting |  0.0491 |
| non_ascii           |  0.1899 |
| bot_like            |  0.0177 |

## Score

|       |   count |   mean |   std |   min |   1% |   10% |   50% |   90% |   99% |   max |
|:------|--------:|-------:|------:|------:|-----:|------:|------:|------:|------:|------:|
| score |   1e+06 |   11.5 | 149.7 |  -889 |   -9 |     1 |     2 |    13 |   152 | 35619 |

- share with score <= 0: 9.3%
- share with score >= 10: 13.0%
- share with score >= 50: 3.1%
- controversial share: 2.96%

## Per-subreddit summary

| subreddit           |     n |   median_words |   mean_score |   p90_score |   controversial |   url_share |
|:--------------------|------:|---------------:|-------------:|------------:|----------------:|------------:|
| AskReddit           | 25000 |             16 |        29.68 |           6 |            0.01 |        0.02 |
| todayilearned       | 25000 |             17 |        22.84 |          18 |            0.03 |        0.04 |
| videos              | 25000 |             18 |        19.43 |          17 |            0.05 |        0.07 |
| marvelstudios       | 25000 |             20 |        17.38 |          24 |            0.01 |        0.02 |
| aww                 | 25000 |             10 |        17.35 |          16 |            0.02 |        0.03 |
| ChapoTrapHouse      | 25000 |             15 |        17.21 |          39 |            0.02 |        0.04 |
| news                | 25000 |             22 |        17.13 |          15 |            0.1  |        0.04 |
| Animemes            | 25000 |              9 |        15.06 |          27 |            0.01 |        0.04 |
| AmItheAsshole       | 25000 |             35 |        14.58 |          18 |            0.05 |        0.04 |
| trashy              | 25000 |             14 |        14.26 |          17 |            0.04 |        0.03 |
| funny               | 25000 |             11 |        14.24 |          15 |            0.04 |        0.03 |
| politics            | 25000 |             20 |        13.81 |          15 |            0.03 |        0.04 |
| movies              | 25000 |             20 |        13.79 |          16 |            0.04 |        0.03 |
| pics                | 25000 |             13 |        13.39 |          10 |            0.05 |        0.03 |
| worldnews           | 25000 |             24 |        12.46 |          11 |            0.09 |        0.07 |
| nfl                 | 25000 |             17 |        12.41 |          23 |            0.03 |        0.02 |
| Showerthoughts      | 25000 |             16 |        12.33 |           7 |            0.01 |        0.12 |
| freefolk            | 25000 |             19 |        12.05 |          16 |            0.03 |        0.02 |
| asoiaf              | 25000 |             31 |        11.58 |          17 |            0.03 |        0.03 |
| SquaredCircle       | 25000 |             15 |        11.29 |          22 |            0.04 |        0.01 |
| gaming              | 25000 |             14 |        10.94 |          10 |            0.03 |        0.02 |
| soccer              | 25000 |             15 |        10.91 |          18 |            0.07 |        0.02 |
| hockey              | 25000 |             13 |        10.77 |          19 |            0.04 |        0.02 |
| The_Donald          | 25000 |             14 |        10.25 |          18 |            0.01 |        0.03 |
| leagueoflegends     | 25000 |             19 |         9.88 |          15 |            0.03 |        0.04 |
| dankmemes           | 25000 |             11 |         9.19 |           9 |            0.01 |        0.27 |
| RoastMe             | 25000 |             11 |         8.67 |           4 |            0    |        0.02 |
| relationship_advice | 25000 |             35 |         8.56 |           8 |            0.02 |        0.01 |
| memes               | 25000 |              9 |         8.55 |          10 |            0.02 |        0.01 |
| nba                 | 25000 |             11 |         8.23 |          11 |            0.05 |        0.01 |
| Pikabu              | 25000 |             10 |         7.79 |          18 |            0.02 |        0.04 |
| teenagers           | 25000 |             10 |         7.54 |           6 |            0    |        0.02 |
| gameofthrones       | 25000 |             27 |         7.37 |           8 |            0.03 |        0.01 |
| apexlegends         | 25000 |             19 |         6.96 |           9 |            0.03 |        0.03 |
| wallstreetbets      | 25000 |             12 |         6.41 |           9 |            0.01 |        0.02 |
| FortNiteBR          | 25000 |             13 |         4.93 |           7 |            0.03 |        0.05 |
| unpopularopinion    | 25000 |             25 |         4.46 |           6 |            0.03 |        0.02 |
| MortalKombat        | 25000 |             16 |         4.28 |           7 |            0.01 |        0.01 |
| gonewild            | 25000 |              8 |         1.38 |           2 |            0    |        0    |
| Market76            | 25000 |             13 |         1.05 |           1 |            0    |        0.18 |

## Top-scored sample per subreddit (first 200 chars)

- **r/AskReddit** (score 35619): [Project SUNSHINE](https://en.wikipedia.org/wiki/Project_SUNSHINE) - in which the US government, in the wake of dropping atomic bombs on Hiroshima and Nagasaki, ordered a major study to better underst
- **r/todayilearned** (score 18690): apparently they recruited nothing but storm troopers to help them
- **r/videos** (score 16982): I think the best part is five minutes later in the episode. They return him to his time and then Pond excitedly goes back to the museum to see what sort of impact they had on his life. And finds that 
- **r/AmItheAsshole** (score 13862): >They found it condescending to give Jessica a prize just for having ASD. Those are some good as parents right there. Glad everything turned out okay! Also, whoever organized the competition are the t
- **r/Showerthoughts** (score 13847): I want to know why every generation thinks they invented casual fucking.
- **r/worldnews** (score 12467): So we’re finally gonna find out what he sounds like.
- **r/news** (score 12100): Why would anyone do that?
- **r/pics** (score 11097): On his Instagram he said he hosted a ladies of Marvel Universe luncheon.
- **r/trashy** (score 10570): Well, it's time to get security cameras to catch this guy when he inevitably fucks with shit. Edit: changed a word
- **r/RoastMe** (score 9824): You’d be terrible at playing poker with blind people. They’d always be able to read your face.
- **r/politics** (score 9715): From the article, "Bill Barr should resign and then apply to be the next White House press secretary, where he can lie all he wants," Lieu said.
- **r/movies** (score 9492): Regardless of how this turns out, I'm just happy Native American actors will get to headline a movie that isnt an old western.
- **r/gaming** (score 8326): Where do I play this?
- **r/funny** (score 7944): I liked the part with the video fx cause I knew when it was funny.
- **r/aww** (score 7417): So intelligent - he knew he was being released - and he knew he wanted to hug those two as a goodbye because once done - he took right off.
- **r/relationship_advice** (score 7151): The strangest thing about this to me is how a woman could write this story in a sub that she knows her boyfriend reads and NOT think that he will recognize the details immediately despite changing nam
- **r/teenagers** (score 7040): The Google doc is titled 'Generation Z Dictionary'.
- **r/marvelstudios** (score 6450): Spoiler: the “plot” thickens in Endgame Edit: this reddit silver...I like it * smashes glass * ANOTHER! (Thank you kind sir)
- **r/unpopularopinion** (score 6393): Being with drunk people isn't fun unless you're drunk as well
- **r/hockey** (score 5358): Despite having a relatively clean season for once, don't forget his extensive rap sheet. **Suspensions and Fines** * [Umberger](https://www.youtube.com/watch?v=UEG7R9qdS5s) - Elbow to Head, [2 Games](
- **r/wallstreetbets** (score 4948): Just unsubscribe from the mailing list
- **r/gameofthrones** (score 4683): If you put that on Margaery men would faint.
- **r/nba** (score 4675): “He got me,” Trump said of Barkley's wall comment. "That f***ing Chuck boomed me." Trump added, “He’s so round,” repeating it four times.
- **r/leagueoflegends** (score 4426): What a nice morning I am gonna have xD edit: I already verified, Kalista can still ult tahm kench with ally inside. Gonna attempt the whole thing within hours. edit2: Expect a video in 1h~ (4:23pm ces
- **r/dankmemes** (score 4304): I don’t have the strength to stand that
- **r/freefolk** (score 4198): We've been anticipating this battle for years. The Red Wedding came out of nowhere.
- **r/soccer** (score 4178): We're always told from the perspective of English fans how despicable Spanish police are but my God how infuriating must it be to have knobheads ruining the city with trash and assaulting workers.
- **r/memes** (score 3946): the original sonic literally looks like a man in a sonic onesie
- **r/apexlegends** (score 3634): Overwatch has been "dead" for 2 years now. Eve Online has been "dead" for 14. If you can get a match reasonably quickly and you're still having fun, the game isn't dead.
- **r/nfl** (score 3106): His watch ended before it started
- **r/asoiaf** (score 3006): I imagine some CGI editor reading this and going ‘oh damn they did notice that island we moved by accident...’
- **r/The_Donald** (score 2760): Japan is the least PC country in the civilized world And it's paying off
- **r/Animemes** (score 2629): Imagine sending your whole school searching into a fucking anime
- **r/FortNiteBR** (score 2618): Lol not only was that shot golden but the rock paper scissors was hilarious. Great clip OP
- **r/ChapoTrapHouse** (score 2217): comrade beanie skateboard go on chapo
- **r/SquaredCircle** (score 2114): I like that Dean Ambrose literally never used Twitter, but Jon Moxley does on his first day back.
- **r/MortalKombat** (score 850): Forst should be a dark blue, Noob ethier black or dark purple, Gearas/Cetrion/Kronika to gold
- **r/Pikabu** (score 547): Имхо, на пикабу я больше не вернусь. Здесь куча сабреддитов на интересующие меня темы. Diy, 3д печать, электровелы, электроника. На пикабу остались три калеки, постящие очередную замену экрана на айфо
- **r/gonewild** (score 372): You posted the same picture in 5 different subreddits- I doubt you're nervous at all.
- **r/Market76** (score 34): Nope, you should just drop it ^*off* ^*at* ^*my* ^*C.A.M.P.*

## Fine-tuning candidate pool

- comments with 8-300 words, no URL, not bot/quote, score >= 5: 176,849
|               |   count |   mean |   std |   min |   25% |   50% |   75% |   max |
|:--------------|--------:|-------:|------:|------:|------:|------:|------:|------:|
| per_subreddit |      40 |   4421 |  1980 |    46 |  3072 |  4402 |  5756 |  9288 |