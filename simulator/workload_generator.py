from dataclasses import dataclass
import pickle

@dataclass
class Request:
    req_id: int
    arrival_time: float
    prompt_toks: list[int]
    output_toks: list[int]

QPS = 1
INPUT_LEN = 20000
OUTPUT_LEN = 200
SIMULATION_TIME = 20 # seconds

current_time = 0.0
requests = []
while current_time < SIMULATION_TIME:
    req_id = len(requests)
    requests.append(Request(
        req_id=req_id,
        arrival_time=current_time,
        prompt_toks=[1] * INPUT_LEN,
        output_toks=[2] * OUTPUT_LEN,
    ))
    current_time += 1.0 / QPS

file_name = f"traces/workload_qps{QPS}_in{INPUT_LEN}_out{OUTPUT_LEN}.pkl"
with open(file_name, "wb") as f:
    pickle.dump(requests, f)