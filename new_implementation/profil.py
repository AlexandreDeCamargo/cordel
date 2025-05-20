import os.path
from typing import List, Dict, Optional
import logging
import json
import code_manipulation
from torch.utils.tensorboard import SummaryWriter


class Profiler:
    def __init__(
            self,
            log_dir: str | None = None,
            pkl_dir: str | None = None,
            max_log_nums: int | None = None,
            early_stop_threshold: float = 0.001,  # MSE threshold for early stopping
            early_stop_patience: int = 10  # Number of iterations to wait after threshold is reached
    ):
        """
        Args:
            log_dir: Folder path for tensorboard log files.
            pkl_dir: Save the results to a pkl file.
            max_log_nums: Stop logging if exceeding max_log_nums.
            early_stop_threshold: MSE threshold for early stopping.
            early_stop_patience: Number of iterations to wait before stopping after threshold is reached.
        """
        logging.getLogger().setLevel(logging.INFO)
        self._log_dir = log_dir
        self._json_dir = os.path.join(log_dir, 'samples')
        os.makedirs(self._json_dir, exist_ok=True)
        self._max_log_nums = max_log_nums
        self._num_samples = 0
        self._cur_best_program_sample_order: Optional[int] = None
        self._cur_best_program_score = float('inf')  # For minimization
        self._evaluate_success_program_num = 0
        self._evaluate_failed_program_num = 0
        self._tot_sample_time = 0
        self._tot_evaluate_time = 0
        self._all_sampled_functions: Dict[int, code_manipulation.Function] = {}

        # Early stopping parameters
        self._early_stop_threshold = early_stop_threshold
        self._early_stop_patience = early_stop_patience
        self._patience_counter = 0
        self._should_stop = False

        if log_dir:
            self._writer = SummaryWriter(log_dir=log_dir)

    def _write_tensorboard(self):
        if not self._log_dir or self._should_stop:
            return

        self._writer.add_scalar(
            'Metrics/Min_MSE',
            self._cur_best_program_score,
            global_step=self._num_samples
        )
        self._writer.add_scalars(
            'Counts/Legal_Illegal_Function',
            {
                'legal': self._evaluate_success_program_num,
                'illegal': self._evaluate_failed_program_num
            },
            global_step=self._num_samples
        )
        self._writer.add_scalars(
            'Time/Total',
            {'sample': self._tot_sample_time, 'evaluate': self._tot_evaluate_time},
            global_step=self._num_samples
        )

    def _write_json(self, programs: code_manipulation.Function):
        sample_order = programs.global_sample_nums or 0
        content = {
            'sample_order': sample_order,
            'function': str(programs),
            'score': programs.score
        }
        path = os.path.join(self._json_dir, f'samples_{sample_order}.json')
        with open(path, 'w') as json_file:
            json.dump(content, json_file)

    def register_function(self, programs: code_manipulation.Function):
        if self._should_stop or (self._max_log_nums and self._num_samples >= self._max_log_nums):
            return

        sample_order = programs.global_sample_nums or 0
        if sample_order not in self._all_sampled_functions:
            self._num_samples += 1
            self._all_sampled_functions[sample_order] = programs
            self._record_and_verbose(sample_order)
            self._write_tensorboard()
            self._write_json(programs)

    def _record_and_verbose(self, sample_orders: int):
        function = self._all_sampled_functions[sample_orders]
        function_str = str(function).strip('\n')
        sample_time = function.sample_time or 0
        evaluate_time = function.evaluate_time or 0
        score = function.score or 0

        # Log function details
        logging.info(f'\n{" Evaluated Function ":=^60}')
        logging.info(f'{function_str}')
        logging.info(f'{"-"*60}')
        logging.info(f'Score        : {score:.6f}')
        logging.info(f'Sample time  : {sample_time:.4f}s')
        logging.info(f'Evaluate time: {evaluate_time:.4f}s')
        logging.info(f'Sample orders: {sample_orders}')
        logging.info(f'{"="*60}\n')

        # Update best function
        if function.score is not None and score < self._cur_best_program_score:
            self._cur_best_program_score = score
            self._cur_best_program_sample_order = sample_orders
            self._patience_counter = 0  # Reset patience counter on improvement
        else:
            self._patience_counter += 1

        # Check for early stopping
        if (self._cur_best_program_score <= self._early_stop_threshold and 
            self._patience_counter >= self._early_stop_patience):
            self._should_stop = True
            logging.info(f'\nEarly stopping triggered! Best MSE: {self._cur_best_program_score:.6f}')

        # Update statistics
        if function.score is not None:
            self._evaluate_success_program_num += 1
        else:
            self._evaluate_failed_program_num += 1

        self._tot_sample_time += sample_time
        self._tot_evaluate_time += evaluate_time

    def should_stop(self) -> bool:
        """Returns True if early stopping conditions are met."""
        return self._should_stop

    def get_best_function(self) -> Optional[code_manipulation.Function]:
        """Returns the best function found so far."""
        if self._cur_best_program_sample_order is not None:
            return self._all_sampled_functions[self._cur_best_program_sample_order]
        return None