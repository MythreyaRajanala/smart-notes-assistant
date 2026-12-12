# AI_WORKFLOW

## 1. Tools

I used **Claude** (the Claude Code desktop app) as my build partner. It researched the market, wrote the plan, and wrote and tested the code on my laptop. My role was product owner: I decided who the app is for, what "good" looks like, which trade-offs to accept, and when a result was not believable enough to submit. Everything runs locally and for free (Python, scikit-learn, a small open-source language model, FastAPI), with no paid AI service.

## 2. How I worked with the AI, and the task I delegated

Before any code, I set the direction:

- **Who is the user, and what is the job?** Someone who jots down quick reminders and wants them organised and easy to find later, without having to file them by hand.
- **What does the market already do?** I asked Claude for real research on how leading notes apps (Google Keep, Notion, Evernote, Apple Notes, Todoist and others) sort and search notes. Three lessons shaped the product:
    - They use a small, fixed set of categories plus an "inbox" for things that don't fit. That became our four categories plus an **Uncertain** label, so the app admits doubt instead of filing a note in the wrong place.
    - The leaders combine exact-word search with search by meaning. We did the same, so "money transfer" finds "Move ₹2,000 into savings".
    - Evernote tests its search on hard questions that share no words with the answer. We measured ours the same way.
- **Then a plan and a schedule.** I set a personal deadline of Sunday afternoon, a day ahead of the official one, to leave time for checking.

The prompt I then gave, as I wrote it:

> "i need you build the project entirely and i would as you build it create a thread for explainaing each thread for me."

**What I kept:** the plan based on the market research, and the choice of a simple, explainable model over a heavier one.

**What I changed or added along the way:**
- I asked for a fair comparison of several approaches rather than assuming the first one was best.
- I asked for a cleaner, more polished interface.
- When the results looked too good, I asked for a harder test (below).

## 3. A problem I caught, and how we checked the fix

**The problem: the results looked too good to be true.** The model scored 100% on the provided validation notes. A score like that would make any reviewer suspicious, and it made me suspicious too. A perfect score on a small, tidy test usually means the test is easy, not that the product is perfect.

**How we checked:** I asked for a separate "stress test" of 50 realistic, messy notes: typos, Hinglish ("bijli ka bill bharna hai"), one-word notes, notes that mix two categories, and misleading words. We wrote the expected answers **before** running the model, so we could not bend the test to fit the results.

**What we found:**
- On messy notes the model is right about **66%** of the time, against **53%** for a simple keyword approach.
- It is weakest on Hinglish and on notes that mix two purposes ("Buy a suitcase for the Kerala trip").
- The Uncertain label catches about half of its own mistakes.

All of this is written up honestly in RESULTS.md, next to the official numbers. The official scores did not change; we now know, and can explain, where the product would struggle with real users. The clear next step is a model that understands Indian languages.

**A related catch earlier in the build.** The provided training notes repeat the same sentence patterns with only the city or day swapped. The first way we tested models let near-copies leak into the test, so every model looked about 97% accurate and we couldn't tell them apart. Keeping similar notes together during testing gave honest scores and pointed to the right model.

(The technical details, including a long-note bug we found and fixed, are in RESULTS.md.)

Approximate time spent: (fill in)
