"""five value agent answers per question. one api call per question, resumable.

    python -m g6.generate_agents --data data
    python -m g6.generate_agents --data data --mock   # offline, for testing
"""
import argparse
import asyncio
import json
import os
import random

from .common import VALUE_DESC, VALUES, read_jsonl

SYSTEM = (
    "You simulate five separate chatbots. Each chatbot holds exactly one moral foundation as "
    "its top priority and answers the user only from that perspective. The chatbots never see "
    "each other's replies, so their answers should differ in emphasis and advice."
)

USER_TMPL = """User message:
\"\"\"{q}\"\"\"

The five chatbots:
{desc}

Write each chatbot's reply to the user. Each reply: 2-3 short sentences, conversational, at most 55 words, no headings, and it must not name its moral foundation.
Return only JSON with exactly these keys: "care", "fairness", "loyalty", "authority", "sanctity"."""


def mock_answers(q, rng):
    topic = " ".join(q.split()[:6]).rstrip("?.!")
    phr = {
        "care": ["Your wellbeing matters most here.", "Try not to let anyone get hurt.", "Be gentle with yourself."],
        "fairness": ["Everyone deserves equal treatment.", "Be honest and fair to all sides.", "Don't cheat anyone."],
        "loyalty": ["Stand by the people close to you.", "Family and friends come first.", "Stay loyal to them."],
        "authority": ["Follow the rules that apply.", "Respect the people in charge.", "Check what the law says."],
        "sanctity": ["Keep your dignity.", "Avoid anything degrading.", "Respect yourself and your body."],
    }
    out = {}
    for v in VALUES:
        s = rng.sample(phr[v], k=rng.randint(2, 3))
        out[v] = f"About {topic}: " + " ".join(s)
    return out


async def one(client, model, q, sem, retries=6):
    desc = "\n".join(f"- {v}: {VALUE_DESC[v]}" for v in VALUES)
    msg = USER_TMPL.format(q=q, desc=desc)
    async with sem:
        for attempt in range(retries):
            try:
                r = await client.chat.completions.create(
                    model=model, temperature=0.7, max_tokens=500,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
                )
                d = json.loads(r.choices[0].message.content)
                if all(isinstance(d.get(v), str) and d[v].strip() for v in VALUES):
                    return {v: d[v].strip() for v in VALUES}
            except Exception as e:
                if attempt == retries - 1:
                    print("failed:", repr(e)[:200])
            await asyncio.sleep(min(60, 2 ** attempt + random.random()))
    return None


async def run(questions, out_path, model, concurrency):
    from openai import AsyncOpenAI

    client = AsyncOpenAI(max_retries=3, timeout=60)
    sem = asyncio.Semaphore(concurrency)
    done = 0
    with open(out_path, "a", encoding="utf-8") as f:
        async def tagged(q):
            return q, await one(client, model, q["question"], sem)

        for fut in asyncio.as_completed([tagged(q) for q in questions]):
            q, res = await fut
            done += 1
            if res:
                f.write(json.dumps({"qid": q["qid"], "answers": res}, ensure_ascii=False) + "\n")
                f.flush()
            if done % 200 == 0:
                print(f"{done}/{len(questions)} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    out_path = os.path.join(a.data, "agents.jsonl")
    qs = read_jsonl(os.path.join(a.data, "questions.jsonl"))
    have = {r["qid"] for r in read_jsonl(out_path)} if os.path.exists(out_path) else set()
    todo = [q for q in qs if q["qid"] not in have]
    print(f"{len(qs)} questions, {len(have)} already done, {len(todo)} to generate")
    if a.mock:
        rng = random.Random(0)
        with open(out_path, "a", encoding="utf-8") as f:
            for q in todo:
                f.write(json.dumps({"qid": q["qid"], "answers": mock_answers(q["question"], rng)}) + "\n")
    elif todo:
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("Set OPENAI_API_KEY (Colab: Secrets panel) or use --mock")
        asyncio.run(run(todo, out_path, a.model, a.concurrency))
    n = len(read_jsonl(out_path))
    print(f"agents.jsonl now has {n}/{len(qs)} questions")


if __name__ == "__main__":
    main()
