"""检查恢复后馆方的实际订单数以及重复调用的结果。"""
import runpy
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path


lab = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'kb/domains/context/context-compaction/reservation.py'))


class ReservationTest(unittest.TestCase):
    def test_lost_receipt(self):
        for committed, expected in [(False, [(None, 0), (1, 1), (1, 1)]),
                                    (True, [(1, 1), (1, 1), (2, 2)])]:
            for strategy, result in zip(('查单', '原键重试', '新键重试'), expected):
                with self.subTest(committed=committed, strategy=strategy):
                    self.assertEqual(lab['trial'](committed, strategy), result)

    def test_changed_copy_does_not_reuse_receipt(self):
        with closing(sqlite3.connect(':memory:')) as service:
            service.execute('CREATE TABLE orders (id INTEGER PRIMARY KEY, op TEXT UNIQUE, book TEXT)')
            lab['reserve'](service, 'op7', 'copy3')
            with self.assertRaises(ValueError):
                lab['reserve'](service, 'op7', 'copy4')
            self.assertEqual(service.execute('SELECT book FROM orders').fetchall(), [('copy3',)])
