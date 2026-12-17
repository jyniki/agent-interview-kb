"""构建请求回执丢失实验。运行结束后清理本地临时数据库。"""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


def init_service(service):
    service.execute('CREATE TABLE jobs (id INTEGER PRIMARY KEY, op TEXT UNIQUE NOT NULL, '
                    'revision TEXT NOT NULL)')


def lookup(service, key, revision):
    row = service.execute('SELECT id, revision FROM jobs WHERE op=?', (key,)).fetchone()
    if row is None:
        return None
    if row[1] != revision:
        raise ValueError('该操作键已绑定另一份代码提交')
    return row[0]


def submit(service, key, revision):
    """相同操作键只能触发一次构建，同键异参拒绝。"""
    with service:
        service.execute('INSERT INTO jobs (op, revision) VALUES (?, ?) '
                        'ON CONFLICT(op) DO NOTHING', (key, revision))
        return lookup(service, key, revision)


def recover(client, service, strategy):
    """本地只保留一条构建意图。服务端是否已提交，需要核实。"""
    key, revision, receipt = client.execute('SELECT op, revision, receipt FROM intent').fetchone()
    if receipt is not None:
        return receipt
    if strategy == '按键查询':
        receipt = lookup(service, key, revision)
        if receipt is None:
            return None  # 在真实网络中，原请求仍可能在途。
    elif strategy == '原键重试':
        receipt = submit(service, key, revision)
    elif strategy == '换键重试':
        # 故意使用新键，展示下游无法把两次调用识别为同一次操作。
        receipt = submit(service, 'op8', revision)
    else:
        raise ValueError(strategy)
    with client:
        client.execute('UPDATE intent SET receipt=? WHERE op=?', (receipt, key))
    return receipt


def trial(committed, strategy):
    with TemporaryDirectory() as d, closing(sqlite3.connect(':memory:')) as service:
        init_service(service)
        db = Path(d) / 'client.db'
        with closing(sqlite3.connect(db)) as client, client:
            client.execute('CREATE TABLE intent (op TEXT PRIMARY KEY, revision TEXT, receipt INTEGER)')
            client.execute('INSERT INTO intent VALUES (?, ?, NULL)', ('op7', 'rev3'))
        if committed:
            submit(service, 'op7', 'rev3')  # 已接收构建请求，但调用方没有保存回执。
        # 重新打开本地数据库，模拟进程重启。两种故障留下同一份本地状态。
        with closing(sqlite3.connect(db)) as client:
            receipt = recover(client, service, strategy)
            if recover(client, service, strategy) != receipt:
                raise AssertionError('重复恢复改变了本地结果')
            count = service.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]
            return receipt, count


if __name__ == '__main__':
    for committed in (False, True):
        for strategy in ('按键查询', '原键重试', '换键重试'):
            receipt, count = trial(committed, strategy)
            fault = '已创建但回执丢失' if committed else '请求未送到'
            status = f'任务 {receipt}' if receipt else '待确认'
            print(f'{fault} | {strategy} | 本地 {status} | 服务端共 {count} 个任务')
