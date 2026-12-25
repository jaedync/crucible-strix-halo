#!/usr/bin/env python3
"""Checks each platform rule of pdLease.qnt on a live Linux kernel.

Usage: python3 -I platform_probe.py

The checks use loopback TCP and Unix socket pairs. P7 runs in a private user and network namespace (unshare -Urn), so
the network of the machine stays as it is. The exit status is 1 when a rule is false.
"""
import errno
import platform
import select
import socket
import subprocess
import sys

RULES = []


def rule(tag, text, source):
    def wrap(check):
        RULES.append((tag, text, source, check))
        return check
    return wrap


def link():
    """A TCP connection on loopback, as the control link: (client, server)."""
    with socket.create_server(('127.0.0.1', 0)) as listener:
        client = socket.create_connection(listener.getsockname())
        server, _ = listener.accept()
    for end in (client, server):
        end.settimeout(5)
    return client, server


def lane():
    ends = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    for end in ends:
        end.setblocking(False)
    return ends


def code(call, *args):
    try:
        call(*args)
    except OSError as error:
        return error.errno
    return 0


@rule('P1', 'a send on a link that the peer closed can pass, and only a later send fails',
      'send(2) EPIPE; RFC 9293 section 3.10.7.4 (a segment to a closed connection gets a reset)')
def p1():
    a, b = link()
    b.close()
    assert a.send(b'frame 6') == 7, 'the first send failed'
    select.select([a], [], [], 5)
    assert code(a.send, b'x') in (errno.EPIPE, errno.ECONNRESET), 'the second send passed'


@rule('P2', 'the close of the peer gives POLLRDHUP and the end of the stream',
      'poll(2) POLLRDHUP; recv(2) "the return value will be 0"')
def p2():
    a, b = link()
    b.close()
    poll = select.poll()
    poll.register(a, select.POLLRDHUP)
    assert poll.poll(5000)[0][1] & select.POLLRDHUP
    assert a.recv(1) == b''


@rule('P3', 'a connect passes before the accept, and the first bytes wait in the backlog', 'listen(2), backlog')
def p3():
    with socket.create_server(('127.0.0.1', 0), backlog=4) as listener:
        client = socket.create_connection(listener.getsockname(), timeout=5)
        client.sendall(b'nonce')
        client.close()
        server, _ = listener.accept()
        server.settimeout(5)
        assert server.recv(5) == b'nonce' and server.recv(1) == b''


@rule('P4', 'frames from before the close stay readable, also when the close sends a reset; then comes the end or ECONNRESET',
      'tcp(7); net/ipv4/tcp.c, tcp_recvmsg_locked reads the receive queue before it looks at sk_err')
def p4():
    a, b = link()
    b.sendall(b'frame 6')
    b.close()
    assert a.recv(7) == b'frame 6' and a.recv(1) == b''
    a, b = link()
    a.sendall(b'not read')
    select.select([b], [], [], 5)
    b.sendall(b'frame 6')
    b.close()
    poll = select.poll()
    poll.register(a, select.POLLHUP)
    assert poll.poll(5000)
    assert a.recv(7) == b'frame 6'
    assert code(a.recv, 1) in (0, errno.ECONNRESET)


@rule('P5', 'a lane is a byte stream in order, and unread bytes of an old transfer come first for the next reader',
      'unix(7) SOCK_STREAM; for the devices the contract in docs/PREFILL_DECODE.md and pd_usb4.h:77-79')
def p5():
    a, b = lane()
    a.send(b'old payload')
    a.send(b'new proof')
    assert b.recv(11) == b'old payload' and b.recv(64) == b'new proof'


@rule('P6', 'a nonblocking lane gives EAGAIN when it is empty and when it is full', 'read(2) and write(2), EAGAIN')
def p6():
    a, b = lane()
    assert code(b.recv, 1) == errno.EAGAIN
    while not (full := code(a.send, bytes(1 << 16))):
        pass
    assert full == errno.EAGAIN


CUT = '''
import socket, subprocess
ip = lambda *a: subprocess.run(["ip", "link", "set", "lo", *a], check=True)
ip("up")
listener = socket.create_server(("127.0.0.1", 0))
a = socket.create_connection(listener.getsockname())
b, _ = listener.accept()
b.setblocking(False)
ip("down")
assert a.send(b"frame 7") == 7
try:
    b.recv(7)
    raise SystemExit("the frame arrived")
except BlockingIOError:
    pass
'''


@rule('P7', 'when the network loses the link, a send passes, no byte arrives and no error comes: only a deadline ends the wait',
      'tcp(7), tcp_retries2 (13 to 30 minutes by default)')
def p7():
    done = subprocess.run(['unshare', '-Urn', sys.executable, '-I', '-c', CUT], capture_output=True, text=True, timeout=30, check=False)
    assert done.returncode == 0, done.stderr.strip()[-300:]


def main():
    print(f'Linux {platform.release()}, Python {platform.python_version()}')
    failed = 0
    for tag, text, source, check in RULES:
        try:
            check()
            print(f'ok   {tag}: {text} [{source}]')
        except (AssertionError, OSError) as failure:
            failed += 1
            print(f'FAIL {tag}: {text}: {failure}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
