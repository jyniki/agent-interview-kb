"""预约回执丢失实验。只用 Python 标准库，运行结束后清理临时数据库。"""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


def reserve(service, key, book):
    """模拟馆方服务。业务键唯一，同键异参拒绝，重复调用返回原单号。"""
    with service:
        service.execute('INSERT INTO orders (op, book) VALUES (?, ?) '
                        'ON CONFLICT(op) DO NOTHING', (key, book))
        order, reserved = service.execute('SELECT id, book FROM orders WHERE op=?', (key,)).fetchone()
        if reserved != book:
            raise ValueError('该操作键已绑定另一册书')
        return order


def recover(client, service, strategy):
    """恢复时只能读本地意图和服务接口，不能知道哪一次写入丢了回执。"""
    key, book, receipt = client.execute('SELECT op, book, receipt FROM intent').fetchone()
    if receipt is not None:
        return receipt
    if strategy == '查单':
        row = service.execute('SELECT id FROM orders WHERE op=?', (key,)).fetchone()
        if row is None:
            return None  # 原请求仍可能在途
        receipt = row[0]
    elif strategy == '原键重试':
        receipt = reserve(service, key, book)
    elif strategy == '新键重试':
        receipt = reserve(service, 'op8', book)
    else:
        raise ValueError(strategy)
    with client:
        client.execute('UPDATE intent SET receipt=? WHERE op=?', (receipt, key))
    return receipt


def trial(committed, strategy):
    with TemporaryDirectory() as d, closing(sqlite3.connect(':memory:')) as service:
        service.execute('CREATE TABLE orders (id INTEGER PRIMARY KEY, op TEXT UNIQUE, book TEXT)')
        db = Path(d) / 'client.db'
        with closing(sqlite3.connect(db)) as client, client:
            client.execute('CREATE TABLE intent (op TEXT PRIMARY KEY, book TEXT, receipt INTEGER)')
            client.execute('INSERT INTO intent VALUES (?, ?, NULL)', ('op7', 'copy3'))
        if committed:
            reserve(service, 'op7', 'copy3')  # 下游已提交，但调用方没拿到返回值
        # 重新打开本地数据库，模拟进程重启。两种故障留下同一份本地状态。
        with closing(sqlite3.connect(db)) as client:
            receipt = recover(client, service, strategy)
            if recover(client, service, strategy) != receipt:
                raise AssertionError('重复恢复改变了本地结果')
            count = service.execute('SELECT COUNT(*) FROM orders').fetchone()[0]
            return receipt, count


if __name__ == '__main__':
    for committed in (False, True):
        for strategy in ('查单', '原键重试', '新键重试'):
            receipt, count = trial(committed, strategy)
            fault = '已写入但回执丢失' if committed else '尚未写入'
            status = f'订单 {receipt}' if receipt else '待确认'
            print(f'{fault} | {strategy} | 本地：{status} | 馆方：{count} 笔')
