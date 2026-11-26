"""CPU模拟检验预热、计时边界、样本选择和汇总。"""
import unittest
from unittest.mock import patch
from src.evaluation.benchmark import measure,select_ids,summarize


class Adapter:
    def __init__(self):self.events=[]
    def prepare(self,s):self.events.append(('prepare',s));return s
    def forward(self,b):self.events.append(('forward',b));return b
    def finish(self,o,b):self.events.append(('finish',o));return [o]
    def synchronize(self):self.events.append(('sync',))
    def reset_peak(self):self.events.append(('reset',))
    def peak_mib(self):return 100.


class BenchmarkTests(unittest.TestCase):
    def test_preheat_excluded_and_phase_sums(self):
        adapter=Adapter()
        ticks=iter([v for start in [0,10,20,30] for v in [start,start+1,start+3,start+6]])
        with patch('src.evaluation.benchmark.time.perf_counter',side_effect=lambda:next(ticks)):
            rows=measure(adapter,['a','b'],warmup=3,repeats=2)
        self.assertEqual([r['frame_id'] for r in rows],['a','b','a','b'])
        self.assertEqual([r['repeat'] for r in rows],[1,1,2,2])
        self.assertEqual(sum(e[0]=='forward' for e in adapter.events),7)
        self.assertEqual(sum(e[0]=='reset' for e in adapter.events),4)
        for row in rows:
            self.assertEqual(row['prepare_seconds'],1)
            self.assertEqual(row['compute_seconds'],2)
            self.assertEqual(row['finish_seconds'],3)
            self.assertEqual(row['pipeline_seconds'],6)
        summary=summarize(rows)
        self.assertAlmostEqual(summary['serial_pipeline_fps'],1/6)
        self.assertEqual(summary['pipeline_seconds']['p95_ms'],6000)
        self.assertEqual(summary['measurements'],4)

    def test_selection_not_accuracy_ranked(self):
        self.assertEqual(select_ids(list('abcde'),3),['a','c','e'])
        self.assertEqual(select_ids(['a','b'],5),['a','b'])
        for values,count in [([],1),(['a','a'],1),(['a'],0)]:
            with self.assertRaises(ValueError):select_ids(values,count)
        with self.assertRaises(ValueError):summarize([])
        with self.assertRaises(ValueError):measure(Adapter(),['a'],warmup=0)


if __name__=='__main__':unittest.main()
