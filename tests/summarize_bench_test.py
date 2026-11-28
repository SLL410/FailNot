import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from summarize_bench import summarize


class SummarizeBenchTest(unittest.TestCase):
    def fixture(self, concurrency=1, prompt=10000, generated=5000, rate=600, prefill=3600):
        meta = {
            'kind': 'engine_benchmark_metadata', 'backend': 'packed4',
            'resident_sessions': concurrency, 'prompt_tokens_per_session': prompt,
            'requested_decode_steps_per_session': generated, 'context': 200000,
            'execution': 'batched_decode', 'eos_suppressed': True,
            'model_sha256': 'checkpoint', 'sources_hash_user_supplied': 'same-build',
        }
        trials = []
        for i in range(1, 6):
            sessions = [{
                'gpu_session': s, 'prefilled_tokens': prompt,
                'actual_decode_tokens': generated, 'final_position': prompt + generated,
                'itl_seconds': [concurrency / rate] * generated,
            } for s in range(concurrency)]
            trials.append({
                'kind': 'engine_trial', 'trial': i, 'sessions': sessions,
                'actual_timed_decode_tokens': concurrency * generated,
                'prefill_new_nonpadding_tokens': concurrency * prompt,
                'aggregate_decode_tokens_per_second': rate,
                'prefill_tokens_per_second': prefill,
            })
        return [meta] + trials

    def result(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trials.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            return summarize(path)

    def shorten(self, trial, session=0, count=1):
        state = trial['sessions'][session]
        state['actual_decode_tokens'] = count
        state['itl_seconds'] = state['itl_seconds'][:count]
        state['final_position'] = state['prefilled_tokens'] + count
        trial['actual_timed_decode_tokens'] = sum(s['actual_decode_tokens'] for s in trial['sessions'])

    def test_decode_targets_at_boundary(self):
        for concurrency, target in ((1, 250), (2, 350), (4, 450)):
            with self.subTest(concurrency=concurrency):
                out = self.result(self.fixture(concurrency=concurrency, rate=target, prefill=3500))
                self.assertEqual(out['decode_target_tokens_s'], target)
                self.assertEqual(out['prefill_target_tokens_s'], 3500)
                self.assertEqual(out['decode_speed_target_median'], 'PASS')
                self.assertEqual(out['decode_speed_target_worst'], 'PASS')
                self.assertEqual(out['decode_speed_target'], 'PASS')
                self.assertEqual(out['prefill_speed_target'], 'PASS')
                self.assertEqual(out['speed_acceptance'], 'PASS')

    def test_decode_below_target_and_unstable_worst(self):
        for concurrency, target in ((1, 250), (2, 350), (4, 450)):
            rows = self.fixture(concurrency=concurrency, rate=target, prefill=3500)
            rows[1]['aggregate_decode_tokens_per_second'] = target - 1
            with self.subTest(concurrency=concurrency):
                out = self.result(rows)
                self.assertEqual(out['decode_speed_target_median'], 'PASS')
                self.assertEqual(out['decode_speed_target_worst'], 'FAIL')
                self.assertEqual(out['speed_acceptance'], 'FAIL')
                for trial in rows[1:]:
                    trial['aggregate_decode_tokens_per_second'] = target - 1
                self.assertEqual(self.result(rows)['decode_speed_target_median'], 'FAIL')

    def test_one_short_session_cannot_pass_even_with_high_rates(self):
        for concurrency in (1, 2, 4):
            for count in (0, 4999):
                with self.subTest(concurrency=concurrency, count=count):
                    rows = self.fixture(concurrency=concurrency)
                    self.shorten(rows[3], concurrency - 1, count)
                    out = self.result(rows)
                    self.assertFalse(out['decode_workload_complete'])
                    self.assertEqual(out['decode_speed_target'], 'FAIL')
                    self.assertEqual(out['speed_acceptance'], 'FAIL')

    def test_short_prefill_cannot_pass_decode(self):
        rows = self.fixture()
        rows[1]['sessions'][0]['prefilled_tokens'] -= 1
        rows[1]['sessions'][0]['final_position'] -= 1
        rows[1]['prefill_new_nonpadding_tokens'] -= 1
        self.assertEqual(self.result(rows)['decode_speed_target'], 'FAIL')

    def test_prefill_is_independent_of_decode_length_and_rate(self):
        for concurrency in (1, 2, 4):
            with self.subTest(concurrency=concurrency):
                rows = self.fixture(concurrency=concurrency, prompt=10000, generated=128, rate=1, prefill=3500)
                self.shorten(rows[1], count=0)
                out = self.result(rows)
                self.assertFalse(out['decode_workload_complete'])
                self.assertEqual(out['prefill_target_tokens_s'], 3500)
                self.assertEqual(out['prefill_speed_target_median'], 'PASS')
                self.assertEqual(out['prefill_speed_target_worst'], 'PASS')
                self.assertEqual(out['prefill_speed_target'], 'PASS')
                self.assertEqual(out['decode_speed_target'], 'NOT_RUN')
                self.assertEqual(out['speed_acceptance'], 'PASS')

    def test_prefill_requires_stable_complete_trials(self):
        rows = self.fixture(prompt=10000, generated=1, prefill=3600)
        rows[2]['prefill_tokens_per_second'] = 3499
        out = self.result(rows)
        self.assertEqual(out['prefill_speed_target_median'], 'PASS')
        self.assertEqual(out['prefill_speed_target_worst'], 'FAIL')
        self.assertEqual(out['speed_acceptance'], 'FAIL')
        rows[2]['prefill_tokens_per_second'] = 3600
        rows[2]['sessions'][0]['prefilled_tokens'] -= 1
        rows[2]['sessions'][0]['final_position'] -= 1
        rows[2]['prefill_new_nonpadding_tokens'] -= 1
        self.assertEqual(self.result(rows)['prefill_speed_target'], 'FAIL')

    def test_other_workloads_are_not_acceptance(self):
        for concurrency, prompt, generated in ((3, 10000, 5000), (1, 512, 32),
                                                (2, 100000, 1), (4, 100000, 1),
                                                (1, 4096, 5000)):
            with self.subTest(concurrency=concurrency, prompt=prompt, generated=generated):
                out = self.result(self.fixture(concurrency, prompt, generated))
                for field in ('decode_speed_target', 'prefill_speed_target', 'speed_acceptance'):
                    self.assertEqual(out[field], 'NOT_RUN')

    def test_invalid_counts_and_session_identity_are_rejected(self):
        original = self.fixture(concurrency=2)
        mutations = (
            lambda t: t.update(actual_timed_decode_tokens=1),
            lambda t: t.update(prefill_new_nonpadding_tokens=1),
            lambda t: t['sessions'].pop(),
            lambda t: t['sessions'][1].update(gpu_session=0),
            lambda t: t['sessions'][1].update(gpu_session=2),
            lambda t: t['sessions'][0].update(actual_decode_tokens=-1),
            lambda t: t['sessions'][0].update(actual_decode_tokens=5001),
            lambda t: t['sessions'][0].update(actual_decode_tokens=1.5),
            lambda t: t['sessions'][0]['itl_seconds'].pop(),
            lambda t: t['sessions'][0].update(final_position=10000),
        )
        for i, mutate in enumerate(mutations):
            with self.subTest(mutation=i):
                rows = copy.deepcopy(original)
                mutate(rows[1])
                with self.assertRaises(ValueError):
                    self.result(rows)

    def test_requires_one_metadata_and_five_distinct_trials_without_failure(self):
        original = self.fixture(generated=1)
        variants = (original[1:], original[:-1], original + [original[0]],
                    original + [{'kind': 'engine_benchmark_failure'}],
                    original[:2] + [original[1]] + original[3:])
        for rows in variants:
            with self.subTest(kinds=[r['kind'] for r in rows]):
                with self.assertRaises(ValueError):
                    self.result(rows)

    def test_nonfinite_and_negative_timings_are_rejected(self):
        for value in (float('nan'), float('inf'), -1):
            for field in ('aggregate_decode_tokens_per_second', 'prefill_tokens_per_second', 'itl_seconds'):
                with self.subTest(value=value, field=field):
                    rows = self.fixture(generated=1)
                    if field == 'itl_seconds':
                        rows[1]['sessions'][0][field] = [value]
                    else:
                        rows[1][field] = value
                    with self.assertRaises(ValueError):
                        self.result(rows)

    def test_cold_start_trial_is_summarized_separately(self):
        rows = self.fixture(concurrency=2, rate=360, prefill=3600)
        cold = {
            'kind': 'engine_cold_trial', 'trial': 0, 'model_load_seconds': 2.5,
            'prefill_seconds': 6.5, 'prefill_tokens_per_second': 3076.9,
            'decode_seconds': 29.0, 'aggregate_decode_tokens_per_second': 344.8,
            'sessions': [{'gpu_session': 0, 'itl_seconds': [0.006, 0.007]},
                         {'gpu_session': 1, 'itl_seconds': [0.006, 0.008]}],
        }
        out = self.result([rows[0], cold] + rows[1:])
        self.assertEqual(out['speed_acceptance'], 'PASS')
        self.assertEqual(out['cold_start']['model_load_seconds'], 2.5)
        self.assertAlmostEqual(out['cold_start']['prefill_tokens_s'], 3076.9)
        self.assertAlmostEqual(out['cold_start']['decode_tokens_s'], 344.8)
        self.assertAlmostEqual(out['cold_start']['host_completion_interval_ms']['p50'], 6.5)


if __name__ == '__main__':
    unittest.main()
