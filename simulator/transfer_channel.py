
class BaseTransferChannel:

    def msg_size_to_bandwidth(self, msg_size):
        pass

    def get_transfer_time(
        self,
        current_time: float, 
        size: int,
    ):
        pass

class CPUToGPUChannel(BaseTransferChannel):
    def __init__(self):
        self.last_job_finished_time = 0.0

        self.low_bw = 25 * 1024 ** 3  # 30 GB/s
        self.high_bw = 50 * 1024 ** 3  # 300 GB

        self.low_bw_mode = True

    def msg_size_to_bandwidth(
        self, 
        msg_size: int, # in bytes
    ) -> float:
        # TODO: fix this hardcode
        if self.low_bw_mode:
            return self.low_bw
        return self.high_bw

    def get_transfer_time(
        self,
        current_time: float,
        size: int,
    ) -> float:
        job_time = size / self.msg_size_to_bandwidth(size)
        if current_time < self.last_job_finished_time:
            job_time = self.last_job_finished_time + job_time - current_time
            self.last_job_finished_time += job_time
            return job_time
        self.last_job_finished_time = current_time + job_time
        return job_time