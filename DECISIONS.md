# Decisions log

Every significant choice goes here. Each entry has the decision, the alternatives I rejected, why, and what would make me change my mind. This file is my interview notes.

## 2026-11-10: Python 3.12, managed with uv

- **Decision:** Use Python 3.12, with uv for the environment and dependencies.
- **Alternatives rejected:** pip with venv; conda; poetry.
- **Reason:** uv is fast, produces a lockfile (uv.lock) so anyone can recreate my exact environment, and handles the environment and dependencies in one tool.
- **Revisit if:** a key library, such as implicit, won't install on Apple Silicon. The fallback is a small BPR model written in PyTorch.
- **Checked 2026-11-13:** implicit 0.7.3 installs and fits a small ALS model on Apple Silicon (arm64, CPU) with Python 3.12, in a throwaway environment. The PyTorch BPR fallback isn't needed for now.

## 2026-11-10: Public datasets only

- **Decision:** Use only the UCSD Goodreads Book Graph, Open Library and my own Book Tracker export. No pirated book files.
- **Alternatives rejected:** Full-text books from LibGen or OceanofPDF.
- **Reason:** The repo is public, so a recruiter can see what it was built on. Pirated data creates legal risk for me, and the recommender doesn't need full book text, because descriptions and reviews are enough to answer the research question.
- **Revisit if:** I need full text for a later experiment. In that case I'd use public-domain books from Project Gutenberg.

## 2026-11-11: Renamed project to Bifrost

- **Decision:** Rename the project from Shelf-Aware to Bifrost (package name `bifrost`).
- **Alternatives rejected:** Shelf-Aware.
- **Reason:** I wanted a cool name, and Shelf-Aware wasn't one. The README explains what Bifrost stands for here.
- **Revisit if:** the name turns out to be misleading.

## 2026-11-11: Positive interaction

- **Decision:** A positive interaction is any row with is_read = 1, whatever the rating. A book that was read but has rating = 0 still counts as positive, because 0 means "not rated", not "disliked". Rows with is_read = 0 are "to-read" shelvings, and I don't use them.
- **Alternatives rejected:** Every row, including to-read shelvings; rating > 0; rating >= 3; rating >= 4.
- **Reason:** About half the poetry rows (1,420,740, or 52.0%) are to-read shelvings with no rating. They only tell me someone wanted to read a book, not that they did. Every rated row is also a read row, so is_read = 1 keeps all the real reading: 1,313,610 rows (48.0%). Requiring rating > 0 would throw away 84,551 reads that simply weren't rated. People rate generously (73.8% of ratings are 4 or 5), so a rating cutoff mostly loses data: rating >= 4 keeps only 33.2% of rows.
- **Revisit if:** the 84,581 reads rated 1 or 2 (6.4% of reads) turn out to hurt the models, or I add a model that uses the rating value itself.

## 2026-11-11: Ordering timestamp

- **Decision:** Order each user's history by date_added. Break ties with date_updated, then book_id, so the order is always the same. If date_added is missing or can't be parsed, drop that row and log how many rows were dropped.
- **Alternatives rejected:** read_at; started_at; filling a missing date_added from date_updated.
- **Reason:** date_added is the only timestamp I can rely on: it is missing in 0 of 2,734,350 poetry rows, and every value falls between 2001 and 2017 (only 67 positives are dated before Goodreads launched in 2007). read_at is missing in 84.5% of rows and has impossible years like 0029 and 2558, and started_at is missing in 88.4%. The catch is that date_added is when someone shelved a book, not when they read it, so a batch of old reads shelved on one day all looks "new".
- **Revisit if:** another genre or my Book Tracker export has date_added missing in more than 1% of rows.

## 2026-11-11: Train, validation and test split

- **Decision:** For each user, sort their positives using the ordering above. The last positive goes to test, the second-to-last goes to validation, and everything before that goes to train. I tune on validation. For the one final test run, I train on train plus validation.
- **Alternatives rejected:** One global date cutoff for all users; a per-user 80/10/10 split by fraction.
- **Reason:** Users have few positives (median 2, 90th percentile 9), so a 10% slice is usually empty: a user with 5 positives would get half a book. Holding out the last two gives every evaluated user exactly one validation book and one test book. Exact ties are rare: only 82 of the 66,657 evaluated users (0.1%) have test and validation books with the same date_added to the second, and the tie-breaks settle them. Same-day ties are not rare: for 19,627 users (29.4%), the test and validation books were added on the same calendar day, so for them "last" often just means "last in a batch shelved together". The validation/train boundary is worse: 113 users (0.2%) tie to the second there and 25,592 (38.4%) tie by day. The earlier figure of 179 users (0.3%) counted ties to the second at either boundary.
- **Revisit if:** I need results where the model never sees the future. With this split, a model can train on books other users added after a test user's test book. A global date cutoff would fix that.

## 2026-11-11: Minimum user history

- **Decision:** A user needs at least 5 positives to be in validation and test, which leaves at least 3 books to train on. Users with fewer than 5 positives are not evaluated, but their positives stay in the training data.
- **Alternatives rejected:** At least 3 positives; at least 10 positives; removing users with fewer than 5 positives completely.
- **Reason:** 66,657 users (23.6% of readers) have 5 or more positives. With a minimum of 3, a user would have just 1 book left to train on. With a minimum of 10, only 27,912 users (9.9%) would be evaluated. I keep light users in training because they matter for cold start: dropping them would remove 29.4% of positives and leave 1,055 books with no reads at all.
- **Revisit if:** the models do better when light users are left out of training, or evaluating 66,657 users is too slow to tune with.

## 2026-11-13: Same-day ties in the split

- **Decision:** Keep the per-user split (last positive is test, second-to-last is validation). Report every metric twice: on all 66,657 evaluated users, and on a clean slice where the held-out book was added on a later day than every earlier positive. For test that slice is 47,030 users (70.6%); for validation it is 41,065 users (61.6%). The leakage test asserts that each test book's date_added is at least as late as every training book's, and strictly a later day inside the clean slice.
- **Alternatives rejected:** (a) split by day, with the whole last day as test and the day before as validation; (b) one global date cutoff for all users; (b′) a global cutoff with each user's first book after it as test.
- **Reason:** Same-day ties are common: 29.4% of evaluated users at the test/validation boundary and 38.4% at validation/train. Splitting by day would leave 14,671 users (22.0%) with no training books and cut training to under half for 18,218 (27.3%). A global cutoff (validation at the 80th percentile of positives, test at the 90th) gives only 15,404 test users with at least 3 training books, and 52.1% of test positives come from users with no history before the cutoff. The next-book variant evaluates only 8,621 users. No single day dominates (the busiest holds 0.18% of positives across 1,289 users), so the ties come from many people shelving small batches, not from a few bulk imports. Keeping the rule keeps every evaluated user, and the clean slice measures how much the ties matter. All numbers are from poetry, before k-core filtering and work mapping.
- **Revisit if:** results on the clean slice differ from the full set by more than the confidence interval, the final genre has a much higher same-day share, or I need a guarantee against cross-user leakage. In that case I'd add (b′) as a secondary check.
- **Checked 2026-12-21:** the first condition is met. Item-kNN's NDCG@20 is 0.1781 on all readers and 0.1098 on the clean slice, a much bigger gap than the confidence intervals. Popularity drops by a similar share (0.0567 to 0.0371), so the order of the two models doesn't change. I report both numbers. Whether to add (b′) was still open here. It's settled in [the test by date](#2026-12-26-a-second-test-by-date-for-books-that-are-really-new).

## 2026-11-13: Young Adult as the main genre

- **Decision:** Use the Goodreads Young Adult subset as the main dataset (34,919,254 interactions, 93,398 books). Fantasy & Paranormal is downloaded as a backup. Poetry stays as the small development and test subset.
- **Alternatives rejected:** Fantasy & Paranormal (55,397,550 interactions, 258,585 books); Romance; Mystery, Thriller & Crime; Children; Comics & Graphic.
- **Reason:** Young Adult is what I actually read, and it fits the "character-driven fiction" pitch. It has the smallest catalog of the fiction genres I considered, which matters because the text model embeds every book's description and reviews: 93k books instead of 259k for Fantasy. 35M interactions is still real scale for a laptop. Mystery leans plot-driven, and Children and Comics don't match what I read. Goodreads has no "adult fiction" subset, so the adult books I read are spread across other genres.
- **Revisit if:** Young Adult is too dense for text to show any cold-start advantage, or personal mode matches too few of my books. Known limit: personal mode will mostly miss the adult fiction in my Book Tracker.

## 2026-11-17: Merging data sets into one big one

- **Decision:** Use all of the Young Adult and Fantasy & Paranormal data together, instead of keeping fantasy as a backup.
- **Alternatives rejected:** Young Adult on its own, with fantasy as a backup.
- **Reason:** Young Adult is a good data set, but there was no reason to leave fantasy out. I like fantasy too, so I didn't want to restrict myself.
- **Revisit if:** the combined data turns out to be too much further down the road.

## 2026-11-17: Merge editions and keep the earliest row

- **Decision:** Count positives per reader and work, not per edition. If a reader has several editions of one work, keep the row with the earliest date_added. Ties go to date_updated, then the lower book_id.
- **Alternatives rejected:** Keep the latest row; keep every edition.
- **Reason:** If editions stayed separate, a reader's test book could be another edition of a book already in their training data, which is a leak. It isn't rare: 101,683 Young Adult reads and 182,976 Fantasy reads were repeat editions. I keep the earliest row because it's when the reader first shelved the book. The latest row could move an old book to the end of a reader's history and change which book is held out.
- **Revisit if:** I want re-reads as a signal, because this rule throws them away.

## 2026-11-17: The most-rated edition represents a work

- **Decision:** Each work gets one row of details (title, description, shelves), taken from its edition with the most ratings. Ties go to the lower book_id. If a work is in both genres, the row with more ratings wins.
- **Alternatives rejected:** The edition with the lowest book_id; always taking the Young Adult row for works in both genres.
- **Reason:** The text model needs one description per work, and the most-rated edition is the one most readers know. The alternatives are simple but arbitrary. It doesn't fix missing descriptions: 2,613 of the 34,916 Young Adult works have a blank one this way, against 2,622 with the lowest book_id. After all filters, 11,810 of 118,717 works (9.9%) have a blank description.
- **Revisit if:** blank or non-English descriptions hurt the text model. Then I'd pick the best description across all of a work's editions.

## 2026-11-17: What counts as fiction

- **Decision:** Keep a work only if its top 10 reader shelves include a fiction tag and no non-fiction tag. Shelves tied with the 10th count too. The tag lists are constants in `data/fiction.py`.
- **Alternatives rejected:** Drop only clearly non-fiction works; no filter; require a tag to hold a minimum share of the votes; exactly 10 shelves with ties broken alphabetically.
- **Reason:** The project is about fiction, and requiring a fiction tag is the cleanest definition. A work with both kinds of tag is ambiguous, so I drop it too. Exactly 10 shelves looked fine until I checked for ties: in 105,388 of 147,425 works (71%), the 10th and 11th shelves have the same number of votes, so the cut-off was arbitrary. Breaking those ties the other way changed the class of 7,324 works (5%). Counting every tied shelf removes the arbitrary choice and keeps 138,782 works instead of 132,847. The rule drops 8,643 works, which hold 1.8% of positives.
- **Revisit if:** tags like "history" or "science" are throwing out real novels, or I need more cold-start books. The 3,367 works dropped for having no useful tag at all are mostly rarely read (median 6 readers, against 20 for the fiction I keep).

## 2026-11-30: Drop works with fewer than 5 readers, keep light readers

- **Decision:** Before the split, drop works with fewer than 5 positives. There is no minimum per reader.
- **Alternatives rejected:** A 5-core (at least 5 per work and per reader, repeated until stable); 10 per work and reader; a higher minimum per work; filtering after the split, on training rows only.
- **Reason:** Works with almost no readers can't be learned from or evaluated reliably, and dropping 19,778 of them costs only 51,555 positives (0.1%). A 5-core would also have deleted about 153,000 light readers, which contradicts my minimum-history decision to keep them in training. I nearly chose it, because 98.9% of positives survive and that number hides how many readers disappear. A minimum of 20 per work would keep only about half the works, and the rarely-read ones are what my question is about. Filtering before the split keeps the pipeline simple. The cost is a mild leak: validation and test rows help decide which works survive.
- **Revisit if:** I want to claim anything about books with almost no readers. This filter removes them, so my cold-start results only cover books with at least 5 readers in total.

## 2026-11-30: work_id as the last tie-break in the split

- **Decision:** Order each reader's history by date_added, then date_updated, then work_id compared as a number. For the split, this replaces the book_id tie-break from 2026-11-11. Merging editions still uses book_id.
- **Alternatives rejected:** Carry book_id through the positives and fiction steps.
- **Reason:** After merging editions, a row is about a work and no longer has a book_id. The last tie-break matters: 260,823 rows from 52,082 readers tie on both dates. Neither id says which book was really read first, so I only need an order that is the same every time. work_id gives me that without changing two finished steps. Comparing it as a number puts 9 before 10.
- **Revisit if:** results on the clean slice differ a lot from the full set, which would mean the order of tied books matters.
- **Checked 2026-12-21:** they do differ a lot (see [same-day ties](#2026-11-13-same-day-ties-in-the-split)). That alone doesn't show the order of tied books matters, because books shelved in one batch are also easier to guess. Testing it would take a second split with the ties reversed.

## 2026-12-21: What counts as a cold-start book

- **Decision:** A book is cold if it has fewer than 20 readers in the training data. I report results for every group (0–4, 5–19, 20–99, 100–999, 1,000–9,999 and 10,000+ readers) and use "cold" for the headline.
- **Alternatives rejected:** Under 5 readers; under 100 readers.
- **Reason:** I fixed this before scoring any model, so the results can't influence it. Under 20 gives 14,387 validation books (2.6%), which is enough for a solid comparison, and covers 41.5% of the catalogue. Under 5 is the strictest meaning of cold but has only 1,477 validation books, so its confidence intervals would be wide. Under 100 would call 77% of the catalogue cold, which weakens the claim. Only training readers count, because that's all a model gets to see.
- **Revisit if:** results change sharply inside the cold group, so one label hides two different stories.

## 2026-12-21: How models are scored

- **Decision:** For each reader, a model ranks every book in the catalogue except the ones in their training history. I compare the top 20 with the one held-out book, using NDCG@20 and Recall@20, and also report catalogue coverage and the mean popularity of the recommendations. When two books have the same score, the one with more training readers goes first, then the lower work_id. Intervals are 95% bootstrap intervals over readers (1,000 resamples). To compare two models, I bootstrap the difference for each reader.
- **Alternatives rejected:** Rank the held-out book against about 100 random books; allow books the reader has already read; leave score ties to row order; compare two models by checking whether their intervals overlap.
- **Reason:** Random books are mostly obscure and easy to beat, so a sampled ranking inflates every score and can even change which model wins (Krichene and Rendle, "On Sampled Metrics for Item Recommendation", KDD 2020). Ranking all 118,717 books is slower but is what a real reader would face. Ties are common for rarely-read books, and the fiction rule already showed me that an arbitrary tie-break can change results, so every model uses the same rule. Differences per reader are a fairer comparison than overlapping intervals, because both models are scored on the same readers.
- **Revisit if:** ranking everything is too slow for tuning. Then I'd tune on a fixed random sample of readers and still report on everyone.

## 2026-12-21: One interface for all models

- **Decision:** A model learns from the training shelves. It then gets a shelf (the books one person has read) and returns a score for every book. One shared evaluator removes the books already read, breaks ties and picks the top 20.
- **Alternatives rejected:** Models that take a user id; letting each model return its own top 20.
- **Reason:** A model that only gets shelves can't see the held-out books, and the same code can recommend to a brand-new reader in the demo. Filtering and breaking ties in one place means no model gains from doing it differently. The cost is speed: scoring everyone takes about 40 seconds, even for popularity.
- **Revisit if:** a model can't work from a shelf alone, or the full run gets too slow to repeat.

## 2026-12-21: How item-kNN measures similarity

- **Decision:** Two books are similar when the same readers have read both (cosine similarity, on read or not read). A reader's say is divided by how many books they've read. Each book on a shelf points to its 5 nearest books, and similarities are raised to the 8th power before they're added up.
- **Alternatives rejected:** Every reader counting the same (plain cosine); 3, 10, 20 or 50 neighbours; lower and higher powers; shrinking similarities that come from few shared readers; using ratings.
- **Reason:** I tried 50 settings on 20,000 random validation readers and took the best NDCG@20, which was 0.1765. Plain cosine with 50 neighbours got 0.1172. With many neighbours, a crowd of weak links to popular books drowns out one strong link, such as the next book in a series. Fewer neighbours and a high power both fix that. Making heavy readers count for less helps most on the books I care about: over all 14,387 cold validation books, NDCG@20 is 0.0580 with it and 0.0527 without. Shrinkage is meant to stop flukes from a few shared readers, but in a quick test it halved the score on cold books. I don't use ratings, because a positive is a read at any rating.
- **Revisit if:** short lists become a problem in the demo. With 5 neighbours, about 18% of readers get fewer than 20 recommendations. 10 neighbours fills most of those lists and scores almost the same (NDCG@20 is 0.0002 lower over all readers).
- **Changed 2026-12-26:** when I moved tuning to the discovery test, the simplest version won: 8 neighbours, power 1, every reader counting the same ([results](results/item_knn_tuning.md)). It scores 0.0749 on the tuning sample, against 0.0616 for the settings above. The high power and the damping were mostly good at finding the next book in a series, which no longer counts. The cost is on cold books: over all 11,266 of them, NDCG@20 is 0.0301 with the new settings and 0.0364 with the old ones. I still tune on the whole test, because one rule for every model is what makes them comparable. Two other things I tried: powers under 1 add at most 0.0006, which is within chance, and letting books link only outside their own series is worse (0.0699 at best).

## 2026-12-26: Judge the models on discovery

- **Decision:** The main test uses only readers whose held-out book is outside every series they had already started, and no model may recommend books from those series. All tuning uses this test, and its results come first. The standard test, where any unread book counts, is reported next to it.
- **Alternatives rejected:** Keep the standard test as the headline and show this one as an extra row; leave series out of it and say nothing; hide those books from the test but still let models recommend them.
- **Reason:** 37.0% of the held-out books continue a series the reader had started, and they give item-kNN 76.6% of its hits. That isn't discovery: nobody needs help finding book 4. It also hides my question. The same people read a whole series, so behaviour always wins there, and text would look useless whatever it can do. On the 345,066 readers that are left, item-kNN's Recall@20 is 0.1638, not 0.3043. Started series have to leave the recommendations too. Otherwise they fill the list, and a model loses points for books the test doesn't count.
- **Known limit:** a familiar author is still an easy win. 18.0% of the discovery books are by an author already on the reader's shelf, and they give item-kNN 39.8% of its hits. For cold books by an author who's new to the reader, it finds only 2 to 4%. I want to report those on their own once the text model is in.
- **Revisit if:** the two tests rank the models differently and I can't explain why.

## 2026-12-26: Which books share a series

- **Decision:** Use the series file that comes with the Goodreads data. Two books are in the same series if their series records match in every field. A book can be in several series, and shared worlds like Discworld count as one.
- **Alternatives rejected:** Read the series from the title, as in "(Harry Potter, #1)"; match series by name only.
- **Reason:** I tried titles first. They show a series for 53.9% of books, against 66.3% in the file, and they miss the Dark Tower and the Harry Potter companion books. In a sample of the discovery test, 11% of the held-out books were in a series the title didn't show, and item-kNN found 29% of those, against 12% of books in no series. That would have flattered it. The ids can't be compared directly, because each one stands for one book's place in one series. The name isn't enough either: at least eight different series are called "The Guardians".
- **Revisit if:** big shared worlds hide too many good recommendations. Goodreads puts 270 of these books in Forgotten Realms.

## 2026-12-26: A second test by date, for books that are really new

- **Decision:** After the five models are built, add a second test with one cut-off date for everyone, July 1, 2016. Models train only on what was shelved before it, and each reader's next book is the test. Until then I call cold books "rarely read", not "new".
- **Alternatives rejected:** Only fix the wording; replace the current split completely; a cut-off in January 2016 or January 2017.
- **Reason:** I ask about new books, but a cold book in my split isn't always new. 26,151 held-out books had under 20 readers when they were shelved, and 11,764 of them found more readers later. The training data includes those later readers, so the models can see the future. One date for everyone stops that. With July 2016, 200,241 readers have at least 5 books before the date, and 14,659 of their next books had under 20 readers at that point. An earlier date leaves less to train on, and a later one leaves fewer readers to test. This answers what I left open under [same-day ties](#2026-11-13-same-day-ties-in-the-split).
- **Open:** some of those next books are in my test split. I have to choose how to keep that closed before I build this.
- **Revisit if:** too few of the new books have a usable description for text to be tested fairly.

## 2026-12-26: Descriptions only, no reviews

- **Decision:** "Book text" means a book's description. I don't use reviews.
- **Alternatives rejected:** Download the review files too, several more gigabytes.
- **Reason:** A new book has a description but no reviews, because reviews only exist once people have read it. Using them would bring reader behaviour back in through the side door. One limit I already know: 13.0% of the cold validation books have no description and 10.7% are marked as not English, against 1.8% and 2.3% of the others. Text can't help with all of them.
- **Revisit if:** descriptions turn out to be too short, or too much like adverts, to tell books apart.

## 2026-12-26: The demo runs in the browser

- **Decision:** The demo is a page on my website: pick a few books, get recommendations with a reason for each, and switch between models. It runs in the browser from small model files. This replaces the FastAPI service, the HNSW index and the Gradio page in my first plan.
- **Alternatives rejected:** A FastAPI service with a demo page; an HNSW index to make search faster.
- **Reason:** Comparing a shelf with all 118,717 books takes about 2 ms, so an index that only gives approximate answers would save nothing. Free hosting for a service goes to sleep, and visitors have to wait for it to wake up, as they do on my Chess Coach demo. A page loads at once and costs nothing. The data terms don't allow sharing the data, so the page gets no descriptions and nobody's reading history.
- **Revisit if:** the model files are too big for a quick first load, or I want to show a backend service.

## Template for new entries

## YYYY-MM-DD: short title

- **Decision:**
- **Alternatives rejected:**
- **Reason:**
- **Revisit if:**
