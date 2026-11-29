from itertools import product
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END

from sim import RunSpec, run_simulation, ModelName
from db import init_db, make_hash, get_run, insert_run

load_dotenv(override=True)
llm = ChatAnthropic(model="claude-haiku-5-5")

CRate = Annotated[float, Field(ge=0.1, le=3.0)]
TempC = Annotated[float, Field(ge=0.0, le=45.0)]

PARSE_PROMPT = """Extract a battery discharge parameter sweep from the request.
- If a range is given (e.g. 'between 0 and 40 °C'), pick 3-4 evenly spaced values.
- Convert Kelvin to °C
- If C-rate or temperature is not mentioned, use [1.0] or [25.0].
- Map model names: 'P2D', 'Newman', 'Doyle-Fuller-Newman' -> DFN. If no model is mentioned, use SPM"""


class SweepSpec(BaseModel):
    model: ModelName = Field("SPM", description="Simulation model. P2D / Doyle-Fuller-Newman = DFN")
    c_rates: list[CRate] = Field(description="Discharge C-rates to simulate")
    temps_C: list[TempC] = Field(description="Ambient temperatures in °C")

    @model_validator(mode="after")
    def limit_runs(self):
        n = len(self.c_rates) * len(self.temps_C)
        if n > 12:
            raise ValueError(f"{n} runs requested, maximum is 12")
        return self

class State(TypedDict, total=False):
    request: str            # user query
    sweep: dict             # SweepSpec as dict
    cached: list[dict]      # results from ledger
    missing: list[dict]     # RunSpecs still to compute (as dicts)
    new: list[dict]         # newly computed results
    answer: str             # final answer


def parse_request(state: State) -> dict:
    extractor = llm.with_structured_output(SweepSpec)
    spec = extractor.invoke([
        ("system", PARSE_PROMPT),
        ("user", state["request"])
    ])
    print(f"[parse] {spec}")
    return {"sweep": spec.model_dump()}

def check_ledger(state: State) -> dict:
    cached, missing = [], []
    for c, t in product(state["sweep"]["c_rates"], state["sweep"]["temps_C"]):
        spec = RunSpec(model=state["sweep"]["model"], c_rate=c, ambient_temp_C=t)
        hit = get_run(make_hash(spec))
        if hit and hit["status"] == "ok":
            cached.append(hit)
        else:
            missing.append(spec.model_dump())
    print(f"[ledger] {len(cached)} cached, {len(missing)} missing")
    return {"cached": cached, "missing": missing}

def run_missing(state: State) -> dict:
    new = []
    for d in state["missing"]:
        spec = RunSpec(**d)
        result = run_simulation(spec)
        insert_run(spec, result)
        new.append({**d, **result})
        print(f"[run] C={spec.c_rate}, T={spec.ambient_temp_C} → {result['status']}")
    return {"new": new}

def summarize(state: State) -> dict:
    rows = state.get("cached", []) + state.get("new", [])
    table = "\n".join(
        f"{r['model']}, C={r['c_rate']}, T={r['ambient_temp_C']}°C: "
        f"capacity={r['capacity_Ah']} Ah, status={r['status']}"
        for r in sorted(rows, key=lambda r: (r["c_rate"], r["ambient_temp_C"]))
    )
    prompt = f"""Question: {state['request']}

    Simulation results:
    {table}

    Answer the question using ONLY these results. Be concise, name trends with numbers,
    and mention any run whose status is not 'ok'."""
    answer = llm.invoke(prompt).text
    return {"answer": answer}

def route_after_ledger(state: State) -> str:
    return "run_missing" if state["missing"] else "summarize"

def build_graph():
    g = StateGraph(State)
    g.add_node("parse_request", parse_request)
    g.add_node("check_ledger", check_ledger)
    g.add_node("run_missing", run_missing)
    g.add_node("summarize", summarize)

    g.add_edge(START, "parse_request")
    g.add_edge("parse_request", "check_ledger")
    g.add_conditional_edges("check_ledger", route_after_ledger,
                            ["run_missing", "summarize"])
    g.add_edge("run_missing", "summarize")
    g.add_edge("summarize", END)
    return g.compile()

if __name__ == "__main__":
    init_db()
    app = build_graph()
    print(app.get_graph().draw_mermaid())   # once, to look at the structure

    question = input("\nQuestion: ")
    result = app.invoke({"request": question})
    print("\n" + result["answer"])