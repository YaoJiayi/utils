from dataclasses import dataclass
from workload_generator import Request
from allocator import (
    BaseAllocator,
    NaiveAllocator
)
from mem_tier import (
    BaseMemoryTier,
    GPUMemoryTier,
    GPUCPUMemoryTier
)
import pickle
import math

@dataclass
class ReqStatus:
    req_id: str

    prompt_toks: list[int]
    output_toks: list[int]

    prefilled_toks: int
    decoded_toks: int

    # "outside", "waiting", "prefill", "decode", "finished",
    # "kv_loading"
    current_stage: str
    current_sched_tokens: int
    loading_finished_time: float

    arrival_time: float
    start_prefill_time: float
    end_time: float
    last_generated_time: float
    ttft: float
    itls: list[float]

    def get_current_stage(self):
        return self.current_stage
    
    def get_first_n_toks(self, n: int) -> list[int]:
        if n <= len(self.prompt_toks):
            return self.prompt_toks[:n]
        else:
            return self.prompt_toks + self.output_toks[:n - len(self.prompt_toks)]
    def update_status_after_sched(
        self,
        current_stage: str,
        current_sched_tokens: int,
        current_time: float,
    ):
        if self.current_stage == "waiting":
            self.start_prefill_time = current_time
        self.current_stage = current_stage
        self.current_sched_tokens = current_sched_tokens

    def update_status_after_run(
        self,
        current_time: float,
    ):
        # update toks
        if self.current_stage == "prefill":
            self.last_generated_time = current_time
            self.prefilled_toks += self.current_sched_tokens
            if self.prefilled_toks == len(self.prompt_toks):
                self.current_stage = "decode"
                self.ttft = current_time - self.arrival_time
        elif self.current_stage == "decode":
            assert self.current_sched_tokens == 1, (
                "In decode stage, current_sched_tokens should be 1"
            )
            self.decoded_toks += 1
            self.itls.append(current_time - self.last_generated_time)
            self.last_generated_time = current_time
        
        self.current_sched_tokens = 0
    
    def update_status_after_preempt(self):
        self.current_stage = "waiting"
        self.prompt_toks = self.prompt_toks + self.output_toks[:self.decoded_toks]
        self.output_toks = self.output_toks[self.decoded_toks:]
        self.prefilled_toks = 0
        self.decoded_toks = 0
    
    def update_after_gpu_hit(self, num_hit_tokens: int):
        assert self.prefilled_toks == 0
        self.prefilled_toks = num_hit_tokens
    
    def update_after_remote_hit(
        self,
        num_hit_tokens: int,
        remote_loading_time: float,
    ):
        self.current_stage = "kv_loading"
        self.prefilled_toks += num_hit_tokens
        self.loading_finished_time = remote_loading_time
    
    def update_after_remote_loading_finished(
        self,
    ):
        self.current_stage = "waiting"


    def check_stop(
        self, 
        current_time: float
    ) -> bool:
        if self.decoded_toks == len(self.output_toks)-1:
            self.current_stage = "finished"
            self.end_time = current_time
            return True
        return False

@dataclass
class Batch:
    num_batched_toks: int
    running_reqs: list[ReqStatus]

# Llama-8b 
PREFILL_TPT = 40000 # 40000 toks/s
DECODE_ITL = 0.012 # 12ms


# FIXME: Support ref_count

class Engine:
    def __init__(self, memory_tier):
        self.memory_tier = memory_tier

        # Each request flow from:
        # outside_reqs -> waiting_reqs -> running_batch -> finished_reqs
        # TODO: Needs to handle preemption
        self.outside_reqs: list[ReqStatus] = []
        self.waiting_reqs: list[ReqStatus] = []
        self.kv_loading_reqs: list[ReqStatus] = []
        self.running_batch = Batch(
            num_batched_toks=0, 
            running_reqs=[]
        )
        self.finished_reqs: list[ReqStatus] = []
 
        # Scheduling parameters
        self.max_num_batched_toks = 8192

        self.current_time = 0.0
    
    def initialize_outside_reqs(
        self,
        requests: list[Request],
    ):
        for req in requests:
            req_status = ReqStatus(
                req_id=req.req_id,
                prompt_toks=req.prompt_toks,
                output_toks=req.output_toks,
                prefilled_toks=0,
                decoded_toks=0,
                current_stage="outside",
                current_sched_tokens=0,
                loading_finished_time=0.0,
                arrival_time=req.arrival_time,
                start_prefill_time=0.0,
                end_time=0.0,
                last_generated_time=0.0,
                ttft=0.0,
                itls=[],
            )
            self.outside_reqs.append(req_status)
        
        # Sort by arrival time
        self.outside_reqs.sort(key=lambda x: x.arrival_time)

    def schedule(self,):
        
        # update running_batch
        self.running_batch.num_batched_toks = 0
        
        # Update running requests
        finished_reqs = []
        for running_req in self.running_batch.running_reqs:
            # update running_req after run
            running_req.update_status_after_run(self.current_time)

            # handle finished requests
            if running_req.check_stop(self.current_time):
                finished_reqs.append(running_req)
                self.finished_reqs.append(running_req)
                self.memory_tier.free_slots_in_gpu(running_req.req_id)
                continue
        for finished_req in finished_reqs:
            self.running_batch.running_reqs.remove(finished_req)

        # Schedule running requests
        preempted_reqs = []
        for running_req in self.running_batch.running_reqs:
            token_budget = self.max_num_batched_toks - self.running_batch.num_batched_toks

            if token_budget <= 0:
                break
            
            # Get num_tokens_to_allocate
            current_stage = running_req.get_current_stage()
            if current_stage == "prefill":
                # check token budget
                tokens_to_allocate = min(
                    len(running_req.prompt_toks) - running_req.prefilled_toks,
                    token_budget
                )
            elif current_stage == "decode":
                tokens_to_allocate = 1
            else:
                raise ValueError(f"Unknown stage {current_stage}")

            # handle mem alloc
            alloc_success = self.memory_tier.allocate_slots_in_gpu(
                running_req.req_id,
                running_req.get_first_n_toks(
                    running_req.prefilled_toks + running_req.decoded_toks + tokens_to_allocate
                ),
                tokens_to_allocate,
            )

            # Handle preemption
            if not alloc_success:
                print(f"Preempt req {running_req.req_id} at time {self.current_time:.3f}s")
                self.memory_tier.free_slots_in_gpu(running_req.req_id)
                preempted_reqs.append(running_req)
                continue


            # update req_status
            running_req.update_status_after_sched(
                current_stage=current_stage,
                current_sched_tokens=tokens_to_allocate,
                current_time=self.current_time,
            )

            # update running_batch
            self.running_batch.num_batched_toks += tokens_to_allocate

        # Schedule waiting requests
        sched_reqs = []
        self.waiting_reqs = self.kv_loading_reqs + self.waiting_reqs
        self.kv_loading_reqs = []
        for waiting_req in self.waiting_reqs:
            # check token budget
            token_budget = self.max_num_batched_toks - self.running_batch.num_batched_toks
            if token_budget <= 0:
                break

            stage = waiting_req.get_current_stage()
            if stage == "waiting":
                # Get GPU cache hit
                tokens_in_gpu = self.memory_tier.try_hit_in_gpu(
                    waiting_req.req_id,
                    waiting_req.prompt_toks,
                )

                waiting_req.update_after_gpu_hit(tokens_in_gpu)

                # Get remote cache hit
                tokens_in_remote, remote_loading_time = \
                    self.memory_tier.try_hit_in_remote(
                        waiting_req.req_id,
                        waiting_req.prompt_toks,
                        tokens_in_gpu,
                        self.current_time,
                    )
                waiting_req.update_after_remote_hit(
                    tokens_in_remote,
                    remote_loading_time,
                )
                if tokens_in_remote > 0:
                    self.kv_loading_reqs.append(waiting_req)
                    continue
            elif stage == "kv_loading":
                # Check if loading is finished
                if waiting_req.loading_finished_time > self.current_time:
                    self.kv_loading_reqs.append(waiting_req)
                    continue
                waiting_req.update_after_remote_loading_finished()

            else:
                raise ValueError(f"Impossible stage {stage}")

            tokens_to_prefill = len(waiting_req.prompt_toks) - \
                waiting_req.prefilled_toks
            if tokens_to_prefill == 0:
                tokens_to_prefill = 1 # re_prefill the last token
                waiting_req.prefilled_toks -= 1
            
            tokens_to_prefill = min(
                tokens_to_prefill,
                token_budget
            )
            
            # TODO(Jiayi): Needs to verify. There's a chance that this will deadlock?
            # as all cache hit reqs' kv caches are pinned.
            # mem alloc
            alloc_success = self.memory_tier.allocate_slots_in_gpu(
                waiting_req.req_id,
                waiting_req.get_first_n_toks(
                    waiting_req.prefilled_toks+tokens_to_prefill
                ),
                tokens_to_prefill
            )
            if not alloc_success:
                break
            
            # update req_status
            waiting_req.update_status_after_sched(
                current_stage="prefill",
                current_sched_tokens=tokens_to_prefill,
                current_time=self.current_time,
            )
            
            # update running_batch
            self.running_batch.running_reqs.append(waiting_req)
            self.running_batch.num_batched_toks += tokens_to_prefill

            sched_reqs.append(waiting_req)
        
        # Remove scheduled requests from waiting queue
        for sched_req in sched_reqs:
            self.waiting_reqs.remove(sched_req)
        
        # Add preempted requests back to waiting queue
        # TODO(Jiayi): maybe prepend is better
        for preempted_req in preempted_reqs:
            preempted_req.update_status_after_preempt()
            self.waiting_reqs.append(preempted_req)
            self.running_batch.running_reqs.remove(preempted_req)
        
        # Sort the KV loading requests by loading_finished_time
        # NOTE: by doing this, we break FCFS a bit.
        self.kv_loading_reqs.sort(
            key=lambda x: x.loading_finished_time
        )
        print(f"KV loading requests: {self.kv_loading_reqs}")
        print("Sched finished")
        print(self.current_time)
        # import pdb; pdb.set_trace()
        
    def run_batch(self):
        # batch_type could be "prefill", "decode", or mixed
        batch_type = None

        # Determine batch type
        for req in self.running_batch.running_reqs:
            stage = req.get_current_stage()
            if batch_type is None:
                batch_type = stage
            elif batch_type != stage:
                batch_type = "mixed"
                break

        # TODO: make more accurate prediction
        # Determine elapsed time
        elapsed_time = 0.0
        if batch_type == "prefill":
            # Handle prefill batch
            elapsed_time = (
                self.running_batch.num_batched_toks / PREFILL_TPT
            )
        elif batch_type == "decode":
            # Handle decode batch
            elapsed_time = DECODE_ITL
        elif batch_type == "mixed":
            # Handle mixed batch
            elapsed_time = max(
                self.running_batch.num_batched_toks / PREFILL_TPT,
                DECODE_ITL
            )
        
        self.current_time += elapsed_time

    def add_requests(self):
        # No requests pending outside
        if len(self.outside_reqs) == 0 and len(self.kv_loading_reqs) == 0:
            return 
        
        if self.running_batch.num_batched_toks == 0:
            # Next arrival time
            next_arrival_time = math.inf
            if len(self.outside_reqs) > 0:
                outside_req = self.outside_reqs[0]
                next_arrival_time = outside_req.arrival_time

            # Next finished kv loading time
            next_kv_loading_time = math.inf
            if len(self.kv_loading_reqs) > 0:
                kv_loading_req = self.kv_loading_reqs[0]
                next_kv_loading_time = kv_loading_req.loading_finished_time

            assert next_arrival_time != math.inf or next_kv_loading_time != math.inf

            if next_kv_loading_time > next_arrival_time:
                self.current_time = next_arrival_time
                outside_req.current_stage = "waiting"
                self.waiting_reqs.append(outside_req)
                del self.outside_reqs[0]
            else:
                self.current_time = next_kv_loading_time
            return

        # Add new requests to the waiting queue
        added_reqs = []
        for req in self.outside_reqs:
            if req.arrival_time > self.current_time:
                break
            self.waiting_reqs.append(req)
            req.current_stage = "waiting"
            added_reqs.append(req)
        
        for req in added_reqs:
            self.outside_reqs.remove(req)
        
        

    def start(self):
        while True:
            self.schedule()
            if len(self.running_batch.running_reqs) == 0:
                # No running requests, jump to next arrival time
                if len(self.outside_reqs) == 0 and len(self.kv_loading_reqs) == 0:
                    print("Simulation finished!!!")
                    return

            self.run_batch()

            self.add_requests()
    
    def print_results(self):
        total_ttft = 0.0
        total_itl = 0.0
        total_jct = 0.0
        total_decoded_toks = 0
        num_requests = len(self.finished_reqs)
        for req in self.finished_reqs:
            print(f"ttft: {req.ttft}")
            total_ttft += req.ttft
            total_itl += sum(req.itls)
            total_decoded_toks += len(req.itls)
            total_jct += req.end_time - req.arrival_time
        
        avg_ttft = total_ttft / num_requests
        avg_itl = total_itl / total_decoded_toks
        avg_jct = total_jct / num_requests

        stop_time = self.finished_reqs[-1].end_time

        print(f"Number of requests: {num_requests}")
        print(f"Average TTFT: {avg_ttft:.3f} s")
        print(f"Average ITL: {avg_itl:.3f} s")
        print(f"Average JCT: {avg_jct:.3f} s")
        print(f"e2e time: {stop_time:.3f} s")



trace_file = "traces/workload_qps1_in20000_out200.pkl"
if __name__ == "__main__":
    with open(trace_file, "rb") as f:
        requests = pickle.load(f)
    memory_tier = GPUCPUMemoryTier(
        num_gpu_pages=10000,
        num_cpu_pages=50000,
        gpu_page_size=16,
        cpu_page_size=16,
    )
    engine = Engine(memory_tier)
    engine.initialize_outside_reqs(requests)
    engine.start()
    engine.print_results()