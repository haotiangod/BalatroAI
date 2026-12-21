"""One authenticated result per connection. No remote file names or commands."""
import ipaddress
import socket
import ssl
import struct
from pathlib import Path

PORT = 47362
MAX = 1200000


def endpoint(folder):
    host = (folder / "host.txt").read_text(encoding="ascii").strip()
    ip = ipaddress.IPv4Address(host)
    if not any(ip in ipaddress.ip_network(net) for net in
               ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")):
        raise ValueError("Expected a local IPv4 address")
    return host, PORT


def context(folder, server=False):
    role, other = ("receiver","sender") if server else ("sender","receiver")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=str(folder / (other + ".crt")))
    ctx.load_cert_chain(folder / (role + ".crt"), folder / (role + ".key"))
    return ctx


def exactly(conn, n):
    output = bytearray()
    while len(output) < n:
        chunk = conn.recv(n-len(output))
        if not chunk:
            raise EOFError("Incomplete transfer")
        output.extend(chunk)
    return bytes(output)


def send(folder, payload, label="Result"):
    if not 0 < len(payload) <= MAX:
        raise ValueError("Bad result size")
    with socket.create_connection(endpoint(folder), timeout=5) as sock:
        sock.settimeout(20)
        with context(folder).wrap_socket(sock, server_hostname="balatro-receiver") as conn:
            conn.sendall(struct.pack("!I",len(payload)) + payload)
            if exactly(conn,2) != b"OK":
                raise ValueError("No confirmation")
    print(label, "- Received and verified on main PC.", flush=True)


def receive(sock, ctx, save):
    sock.settimeout(12)
    with ctx.wrap_socket(sock, server_side=True) as conn:
        size, = struct.unpack("!I", exactly(conn,4))
        if not 0 < size <= MAX:
            raise ValueError("Bad result size")
        completed = save(exactly(conn,size))
        conn.sendall(b"OK")
        return completed
