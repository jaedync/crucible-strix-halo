"""Proof that a reply came from the Rust binary.

invoke() tests: the Rust handler sends the canary header right after each status; the adapter takes it out of the
headers that the test sees and fails the test when a status came without it. Listener tests: the listening socket
must belong to the Rust process (its inode is in /proc/<pid>/fd)."""
import os


def socket_inodes(port):
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = open(table).read().splitlines()[1:]
        except FileNotFoundError:
            continue
        for line in lines:
            fields = line.split()
            local, state, inode = fields[1], fields[3], fields[9]
            if state == "0A" and int(local.rsplit(":", 1)[1], 16) == port:
                inodes.add(inode)
    return inodes


def owns_listener(pid, port):
    wanted = {f"socket:[{inode}]" for inode in socket_inodes(port)}
    if not wanted:
        return False
    fd_dir = f"/proc/{pid}/fd"
    for name in os.listdir(fd_dir):
        try:
            if os.readlink(os.path.join(fd_dir, name)) in wanted:
                return True
        except OSError:
            continue
    return False
