"""检查恢复后的构建编号、实际任务数和操作键冲突。"""
import runpy
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path


lab = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'kb/domains/context/context-compaction/job_recovery.py'))


class JobRecoveryTest(unittest.TestCase):
    def test_lost_receipt(self):
        for committed, expected in [(False, [(None, 0), (1, 1), (1, 1)]),
                                    (True, [(1, 1), (1, 1), (2, 2)])]:
            for strategy, result in zip(('按键查询', '原键重试', '换键重试'), expected):
                with self.subTest(committed=committed, strategy=strategy):
                    self.assertEqual(lab['trial'](committed, strategy), result)

    def test_changed_revision_does_not_reuse_receipt(self):
        with closing(sqlite3.connect(':memory:')) as service:
            lab['init_service'](service)
            lab['submit'](service, 'op7', 'rev3')
            for method in ('lookup', 'submit'):
                with self.subTest(method=method), self.assertRaises(ValueError):
                    lab[method](service, 'op7', 'rev4')
            self.assertEqual(service.execute('SELECT revision FROM jobs').fetchall(), [('rev3',)])

    def test_late_arrival_after_empty_lookup(self):
        with closing(sqlite3.connect(':memory:')) as service, closing(sqlite3.connect(':memory:')) as client:
            lab['init_service'](service)
            client.execute('CREATE TABLE intent (op TEXT PRIMARY KEY, revision TEXT, receipt INTEGER)')
            client.execute('INSERT INTO intent VALUES (?, ?, NULL)', ('op7', 'rev3'))
            self.assertIsNone(lab['recover'](client, service, '按键查询'))
            job = lab['submit'](service, 'op7', 'rev3')
            self.assertEqual(lab['recover'](client, service, '原键重试'), job)
            self.assertEqual(client.execute('SELECT receipt FROM intent').fetchone(), (job,))
            self.assertEqual(service.execute('SELECT COUNT(*) FROM jobs').fetchone(), (1,))
