import contextlib
import csv
import json
import math
import os
import random
import sys
import time

try:
    from origami_greedy import Origami
    from log import get_logger
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from origami_greedy import Origami
    from log import get_logger


@contextlib.contextmanager
def _suppress_stdout():
    """Silence print() calls (not logging) during bulk simulation."""
    old = sys.stdout
    sys.stdout = open(os.devnull, "w")
    try:
        yield
    finally:
        sys.stdout.close()
        sys.stdout = old


class Simulation(Origami):
    """
    Encode/decode simulation on random binary strings.

    For each trial:
      1. Generate a random binary string of `bits_per_string` bits.
      2. Split it into origami nodes using the standard layout.
      3. Encode every node.
      4. Inject a random number of bit-flip errors (0 … max_errors_per_node).
      5. Decode every (possibly corrupted) node.
      6. Write one CSV row per node with the results.

    CSV columns
    -----------
    trial_id, node_idx, data_bits_per_origami,
    original_data, encoded_stream,
    num_errors, error_positions,
    received_stream, decoded_data, decoded_index,
    success, decode_time_s
    """

    def __init__(self, parity_number: int = 40, scheme: str = "last_two", verbose: int = 0):
        super().__init__(verbose=verbose)
        self.parity_number = parity_number
        self.scheme = scheme
        self.logger = get_logger(verbose, __name__)

    # ------------------------------------------------------------------
    # Layout helper (mirrors ProcessFile._find_optimum_index_bits)
    # ------------------------------------------------------------------
    def _find_optimum_index_bits(self, bits_needed: int, parity_number: int):
        total = self.row * self.column
        checksum_n = len(self.get_checksum_relation(parity_number))
        parity_n = len(self.get_parity_relation(parity_number))
        available = total - checksum_n - parity_n - 4  # 4 orientation bits

        for i in range(1, available):
            data_bits = available - i
            segs = math.ceil(bits_needed / data_bits)
            if 2 ** i >= segs:
                return i, data_bits, segs
        raise ValueError(
            f"String of {bits_needed} bits is too large to encode "
            f"with parity_number={parity_number}"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _random_binary(length: int) -> str:
        return "".join(random.choice("01") for _ in range(length))

    @staticmethod
    def _inject_errors(stream: str, num_errors: int, erasure_only: bool = True):
        """
        Flip `num_errors` bits at distinct random positions.

        erasure_only=True  (default): only flip 1→0 (DNA strand-loss / erasure model).
        erasure_only=False           : random flip in either direction.

        Returns (corrupted_stream, sorted_list_of_positions).
        """
        bits = list(stream)
        if erasure_only:
            one_positions = [i for i, b in enumerate(bits) if b == "1"]
            positions = random.sample(one_positions, min(num_errors, len(one_positions)))
            for p in positions:
                bits[p] = "0"
        else:
            positions = random.sample(range(len(bits)), min(num_errors, len(bits)))
            for p in positions:
                bits[p] = "1" if bits[p] == "0" else "0"
        return "".join(bits), sorted(positions)

    # ------------------------------------------------------------------
    # Main simulation
    # ------------------------------------------------------------------
    def run(
        self,
        num_trials: int,
        bits_per_string: int,
        max_errors_per_node: int,
        output_csv: str,
        threshold_data: int = 2,
        threshold_parity: int = 3,
        maximum_number_of_error: int = 5,
        false_positive: int = 0,
        suppress_print: bool = True,
        erasure_only: bool = True,
    ) -> None:
        """
        Run the simulation and write results to `output_csv`.

        Parameters
        ----------
        num_trials : int
            Number of independent random strings to generate.
        bits_per_string : int
            Number of bits in each random string.
        max_errors_per_node : int
            Upper bound on injected bit-flip errors per node; actual count
            is drawn uniformly from [0, max_errors_per_node].
        output_csv : str
            Output CSV file path.
        threshold_data : int
            Data-bit mismatch threshold passed to the decoder.
        threshold_parity : int
            Parity-bit mismatch threshold passed to the decoder.
        maximum_number_of_error : int
            Max simultaneous corrections the greedy decoder will attempt.
        false_positive : int
            False-positive tolerance passed to the decoder.
        suppress_print : bool
            Silence internal print() calls during bulk simulation.
        erasure_only : bool
            If True (default), only inject 1→0 bit flips (DNA strand-loss /
            erasure model matching wet lab). If False, flip in either direction.
        """
        _, data_bit, segment_count = self._find_optimum_index_bits(
            bits_per_string, self.parity_number
        )
        self.logger.info(
            "Layout: %d bits/origami, %d nodes/string, parity_number=%d",
            data_bit, segment_count, self.parity_number,
        )

        header = [
            "trial_id",
            "node_idx",
            "data_bits_per_origami",
            "original_data",
            "encoded_stream",
            "num_errors",
            "error_positions",
            "received_stream",
            "decoded_data",
            "decoded_index",
            "success",
            "decode_time_s",
        ]

        total_rows = num_trials * segment_count
        successes = 0

        with open(output_csv, "w", newline="") as fout:
            writer = csv.writer(fout)
            writer.writerow(header)

            for trial in range(num_trials):
                raw_binary = self._random_binary(bits_per_string)

                for node_idx in range(segment_count):
                    start = node_idx * data_bit
                    node_data = raw_binary[start: start + data_bit].ljust(data_bit, "0")

                    # Encode
                    if suppress_print:
                        with _suppress_stdout():
                            encoded = self._encode(
                                node_data, node_idx, data_bit, self.parity_number, self.scheme
                            )
                    else:
                        encoded = self._encode(
                            node_data, node_idx, data_bit, self.parity_number, self.scheme
                        )

                    # Inject errors
                    num_errors = random.randint(0, max_errors_per_node)
                    if num_errors > 0:
                        received, error_positions = self._inject_errors(
                            encoded, num_errors, erasure_only=erasure_only
                        )
                    else:
                        received, error_positions = encoded, []

                    # Decode
                    t0 = time.time()
                    if suppress_print:
                        with _suppress_stdout():
                            result = self.decode(
                                received, threshold_data, threshold_parity,
                                maximum_number_of_error, false_positive,
                            )
                    else:
                        result = self.decode(
                            received, threshold_data, threshold_parity,
                            maximum_number_of_error, false_positive,
                        )
                    decode_time = round(time.time() - t0, 4)

                    if result == -1:
                        decoded_data = ""
                        decoded_index = ""
                        success = False
                    else:
                        decoded_data = result.get("binary_data", "")
                        decoded_index = result.get("index", "")
                        success = (decoded_data == node_data) and (decoded_index == node_idx)

                    if success:
                        successes += 1

                    writer.writerow([
                        trial,
                        node_idx,
                        data_bit,
                        node_data,
                        encoded,
                        num_errors,
                        json.dumps(error_positions),
                        received,
                        decoded_data,
                        decoded_index,
                        int(success),
                        decode_time,
                    ])

                if (trial + 1) % max(1, num_trials // 10) == 0 or trial == num_trials - 1:
                    print(
                        f"  Trial {trial + 1}/{num_trials} done  "
                        f"(running success rate: {successes}/{(trial+1)*segment_count})"
                    )

        print(
            f"\nSimulation complete: {num_trials} trials × {segment_count} nodes/trial"
            f" = {total_rows} total rows\n"
            f"Success rate: {successes}/{total_rows} "
            f"({100*successes/total_rows:.1f}%)\n"
            f"Results → {output_csv}"
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Simulation: encode/decode random strings with optional error injection"
    )
    parser.add_argument(
        "-n", "--num_trials", type=int, default=10,
        help="Number of random strings to test (default: 10)",
    )
    parser.add_argument(
        "-b", "--bits", type=int, default=150,
        help="Number of bits per random string (default: 150). "
             "Must be in [95, 184] for parity_number=24 to yield 46 data bits/node, "
             "and in [121, 232] for parity_number=40 to yield 29 data bits/node.",
    )
    parser.add_argument(
        "-e", "--max_errors", type=int, default=3,
        help="Max bit-flip errors injected per node, drawn from [0, max_errors] (default: 3)",
    )
    parser.add_argument(
        "-o", "--output", default="simulation_results.csv",
        help="Output CSV file path (default: simulation_results.csv)",
    )
    parser.add_argument(
        "-pn", "--parity_number", type=int, default=40,
        help="Parity scheme number: 16, 24, or 40 (default: 40)",
    )
    parser.add_argument("--threshold_data", type=int, default=2)
    parser.add_argument("--threshold_parity", type=int, default=3)
    parser.add_argument("--max_error_correction", type=int, default=8)
    parser.add_argument("--false_positive", type=int, default=0)
    parser.add_argument(
        "-v", "--verbose", type=int, default=0,
        help="Verbosity: 0=errors only, 1=debug, 2=info, 3=warning (default: 0)",
    )
    parser.add_argument(
        "--no_suppress", action="store_true",
        help="Show all internal print output (very verbose)",
    )
    parser.add_argument(
        "--random_flip", action="store_true",
        help="Inject errors in both directions (0→1 and 1→0). "
             "Default is erasure-only (1→0), matching the DNA wet-lab model.",
    )
    parser.add_argument(
        "--scheme", default="last_two",
        choices=["first_two", "last_two", "last_two_v1"],
        help="Parity-24 mapping scheme (default: last_two). "
             "last_two_v1 is the original pre-Dec-2026 mapping.",
    )
    args = parser.parse_args()

    sim = Simulation(parity_number=args.parity_number, scheme=args.scheme, verbose=args.verbose)
    sim.run(
        num_trials=args.num_trials,
        bits_per_string=args.bits,
        max_errors_per_node=args.max_errors,
        output_csv=args.output,
        threshold_data=args.threshold_data,
        threshold_parity=args.threshold_parity,
        maximum_number_of_error=args.max_error_correction,
        false_positive=args.false_positive,
        suppress_print=not args.no_suppress,
        erasure_only=not args.random_flip,
    )
