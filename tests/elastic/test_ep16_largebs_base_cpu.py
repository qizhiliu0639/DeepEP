import unittest
from ep16_largebs_sim_common import BankModel, QueueModel, wave_ready, Task, run_tasks


class ProtocolTests(unittest.TestCase):
    def test_ro_so_wrap_credit(self):
        for seed in range(20):
            q = QueueModel(8, seed)
            for wave in range(10):
                for k in range(13):
                    q.put(('payload', wave, k), k)
                q.put(('signal', wave), wave+1, so=True)
                while q.step():
                    for w in range(wave+1):
                        if ('signal', w) in q.memory:
                            self.assertTrue(all(('payload', w, k) in q.memory for k in range(13)))
            q.quiet()
            self.assertGreater(q.wraps, 0)
            self.assertGreater(q.credit_so, 0)
            self.assertEqual(q.head, q.tail)

    def test_bank_ten_replays_and_slow_consumer(self):
        b = BankModel(range(3))
        for epoch in range(1, 11):
            b.acquire(epoch)
            b.consume(epoch, 0)
            b.consume(epoch, 2)
            with self.assertRaises(RuntimeError):
                b.acquire(epoch+2)
            b.consume(epoch, 1)
            self.assertEqual(b.credit[(epoch-1)&1], epoch)

    def test_nonblocking_bidirectional_stage_dag(self):
        # Both FM->Clos fold and Clos->FM relay run on every rank. Final is
        # deliberately placed first in the task list; blocking list order fails.
        for seed in range(10):
            tasks, output = [], set()
            for rank in range(16):
                for wave in range(4):
                    fm, clos = ('fm',rank,wave), ('clos',rank,wave)
                    fold, relay = ('fold',rank,wave), ('relay',rank,wave)
                    final = ('final',rank,wave)
                    tasks.append(Task(final, frozenset({fold,relay}),
                                      lambda key=final: output.add(key), 1))
                    tasks.append(Task(fold, frozenset({('fm',rank^1,wave)}), lambda: None))
                    tasks.append(Task(relay, frozenset({('clos',rank^2,wave)}), lambda: None))
                    tasks.append(Task(fm, frozenset(), lambda: None))
                    tasks.append(Task(clos, frozenset(), lambda: None))
            run_tasks(tasks, seed)
            self.assertEqual(len(output), 64)
        with self.assertRaises(RuntimeError):
            run_tasks([Task(('a',), frozenset({('b',)}), lambda: None)])

    def test_two_owner_empty_wave_join(self):
        self.assertFalse(wave_ready({0: 4}, [0, 1], 4))
        self.assertFalse(wave_ready({0: 4, 1: 3}, [0, 1], 4))
        self.assertTrue(wave_ready({0: 4, 1: 4}, [0, 1], 4))


if __name__ == '__main__':
    unittest.main()
