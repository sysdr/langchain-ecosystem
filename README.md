# Ship It with LangChain

Code for the free lessons of **Ship It with LangChain**, a 30-day build-along course on the LangChain ecosystem
(LangChain, LangChain Core and LangGraph). One project grows across the course: **Fieldnote**, a research and
support agent that cites its sources, calls tools, remembers customers, waits for a human before acting, streams
its progress and passes an evaluation gate.

Course and daily lessons: https://langchaineco.substack.com

This repository holds lessons 1–3 (free). The full course code lives in a private repository for paid members.

## Run a lesson

Every lesson runs and is tested offline, with no API key: tests use LangChain's fake chat models.

```bash
cd lesson-01/code
python -m pip install -r requirements.txt
python -m pytest -v
python main.py
```

Each lesson folder also has the article, the implementation guide, the diagrams and a `manifest.json` with the
exact setup, test and run commands used to verify it.
