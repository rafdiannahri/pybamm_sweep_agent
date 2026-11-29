from dotenv import load_dotenv
load_dotenv()

import pybamm
sim = pybamm.Simulation(pybamm.lithium_ion.SPM(),
                        parameter_values=pybamm.ParameterValues("Chen2020"))
sol = sim.solve([0, 3600])
print("PyBaMM OK, final voltage:", sol["Voltage [V]"].entries[-1])

from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-sonnet-5-5")
print("LLM OK:", llm.invoke("Reply with just: ready").content)

import langgraph, sqlite3
print("LangGraph + SQLite OK")