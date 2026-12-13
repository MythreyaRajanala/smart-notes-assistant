# AI_WORKFLOW

## 1. Tools

I built this project with Claude, using the Claude Code desktop app. Claude did the market research, wrote the plan, and wrote and tested the code on my laptop. I acted as the product owner. I decided who the app is for, what a good result looks like, which trade-offs to accept, and when a result was too good to believe. Everything runs locally and costs nothing: Python, scikit-learn, a small open-source language model and FastAPI. No paid AI service is involved.

## 2. How I worked with the AI, and the task I delegated

I set the direction before any code was written. First I thought about the user: someone who jots down quick reminders and wants them sorted and easy to find later, without filing them by hand.

Then I asked Claude for real research on how the leading notes apps (Google Keep, Notion, Evernote, Apple Notes, Todoist and others) sort and search notes. Three things from that research shaped the product:

- These apps use a small, fixed set of categories plus an "inbox" for anything that doesn't fit. That became our four categories plus an Uncertain label, so the app admits when it isn't sure instead of filing a note in the wrong place.
- The leading apps combine exact-word search with search by meaning. We did the same, so searching "money transfer" finds "Move ₹2,000 into savings".
- Evernote tests its search with questions that share no words with the answer. We measured our search the same way.

After that I asked for a plan and a schedule. I set my own deadline of Sunday afternoon, a day before the official one, so I would have time to check everything.

This is the prompt I gave, exactly as I wrote it:

> "i need you build the project entirely and i would as you build it create a thread for explainaing each thread for me."

I kept the plan that came out of the market research, and the choice of a simple model I can explain over a heavier one. Along the way I asked for three changes: a fair comparison of several approaches instead of trusting the first one, a cleaner and more polished interface, and a harder test once the results looked too good.

## 3. A problem I caught, and how we checked the fix

The model scored 100% on the provided validation notes. That made me suspicious, and I expected a reviewer would feel the same. A perfect score on a small, tidy test set usually means the test is easy.

To check, I asked for a separate stress test of 50 realistic, messy notes: typos, Hinglish ("bijli ka bill bharna hai"), one-word notes, notes that mix two categories, and notes with misleading words. We wrote down the correct answers before running the model, so the test couldn't be adjusted to fit the results.

What we found:

- On the messy notes the model was right about 66% of the time, against 53% for a simple keyword approach.
- It does worst on Hinglish and on notes with two purposes, like "Buy a suitcase for the Kerala trip".
- The Uncertain label flags about half of the model's own mistakes.

RESULTS.md reports all of this next to the official numbers, which did not change. I now know where the app would struggle with real users and can explain why. The next improvement would be a model that understands Indian languages.

We caught a related problem earlier in the build. The training notes repeat the same sentence patterns with only the city or day swapped. Our first way of testing let near-copies of training notes into the test, so every model looked about 97% accurate and we couldn't tell them apart. Once similar notes were kept together during testing, the scores became realistic and showed which model was actually better.

RESULTS.md has the technical details, including a bug with very long notes that we found and fixed.

Approximate time spent: about 3 hours on ideas, market research and building, plus 2 to 3 hours on preparation and corrections.
