"""CLI runner. Handles the interrupt: prints questions, reads answers, resumes on same thread.
Usage: python main.py "Data Analyst, Bangalore"  [--out samples/run1]"""
import argparse
import json
import os
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

from scout.graph import build_graph  # noqa: E402  (after load_dotenv so env is set)


def run(request: str, out: str | None = None, answers: list[str] | None = None) -> dict:
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    answers = list(answers or [])
    result = graph.invoke({"raw_request": request}, cfg)
    while "__interrupt__" in result:                       # paused for the human
        qs = result["__interrupt__"][0].value["questions"]
        print("\nI need a bit more info:")
        for i, q in enumerate(qs, 1):
            print(f"  {i}. {q}")
        if answers:                                        # scripted (used for samples)
            reply = [answers.pop(0) for _ in qs if answers]
        else:
            reply = [input(f"  answer {i}> ") for i in range(1, len(qs) + 1)]
        result = graph.invoke(Command(resume=reply), cfg)  # same thread_id -> resumes
    print("\n" + result["brief_markdown"])
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out + ".json", "w") as f:
            json.dump(result["brief"], f, indent=2)
        with open(out + ".md", "w", encoding="utf-8") as f:
            f.write(result["brief_markdown"])
        print(f"\nsaved {out}.json / {out}.md")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--out")
    ap.add_argument("--answer", action="append", help="scripted answer to a clarifying question (repeatable)")
    a = ap.parse_args()
    run(a.request, a.out, a.answer)