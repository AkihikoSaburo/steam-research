"""Jalankan Spark di laptop ini supaya bisa dipakai teman lewat IP (Spark Connect).

    .venv/bin/python src/spark_server.py
    .venv/bin/python src/spark_server.py --memory 8g --port 15002

Hentikan dengan Ctrl+C. Cara menyambung dicetak saat server dijalankan.

Pemegang token bisa menjalankan kode Python dan mengubah file di laptop ini,
jadi bagikan hanya ke teman sekelompok. Koneksinya tidak dienkripsi: pakai
hanya di jaringan yang dipercaya dan jangan buka port-nya ke internet.
"""

import argparse
import os
import secrets
import socket
import subprocess
import sys
from pathlib import Path

import pyspark

PROJECT_DIR = Path(__file__).resolve().parent.parent
TEMP_DIR = PROJECT_DIR / ".spark-tmp"
TOKEN_FILE = TEMP_DIR / "connect-token"


def get_token(renew: bool = False) -> str:
    """Token disimpan supaya teman tidak perlu mengganti alamat tiap restart."""
    if renew or not TOKEN_FILE.exists():
        TEMP_DIR.mkdir(exist_ok=True)
        TOKEN_FILE.unlink(missing_ok=True)
        TOKEN_FILE.touch(mode=0o600)
        TOKEN_FILE.write_text(secrets.token_hex(16))
    return TOKEN_FILE.read_text().strip()


def get_lan_ip() -> str:
    """IP yang dipakai untuk keluar ke jaringan. Tidak ada paket yang dikirim."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Server Spark Connect")
    parser.add_argument("--port", type=int, default=15002)
    parser.add_argument("--memory", default="4g", help="memori Spark (bawaan: 4g)")
    parser.add_argument(
        "--new-token", action="store_true", help="ganti token; token lama tidak berlaku"
    )
    args = parser.parse_args()

    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", args.port))
        except OSError as error:
            sys.exit(f"Port {args.port} tidak bisa dipakai ({error}). Coba --port lain.")

    token = get_token(args.new_token)
    # Client Spark menolak parameter `token` tanpa TLS, jadi token dikirim
    # sebagai header authorization biasa.
    url = f"sc://{get_lan_ip()}:{args.port}/;authorization=Bearer%20{token}"
    version = pyspark.__version__
    python = f"{sys.version_info.major}.{sys.version_info.minor}"

    print(f"""
Di laptop teman (tidak perlu Java; Python {python} jika memakai UDF):

    pip install "pyspark-client=={version}" "pandas<3"

    from pyspark.sql import SparkSession
    spark = SparkSession.builder.remote("{url}").getOrCreate()
    spark.read.parquet("parquet/fact_reviews").show(5)

Path dibaca dari folder project di laptop ini. Ctrl+C untuk berhenti.
""", flush=True)

    settings = {
        "spark.connect.grpc.binding.address": "0.0.0.0",
        "spark.connect.grpc.binding.port": args.port,
        "spark.local.dir": TEMP_DIR,
        "spark.sql.shuffle.partitions": 64,
        "spark.sql.session.timeZone": "UTC",
        "spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS",
        # Query beberapa orang berbagi CPU, tidak saling menunggu.
        "spark.scheduler.mode": "FAIR",
    }
    command = [
        str(Path(pyspark.__file__).parent / "bin" / "spark-submit"),
        "--class", "org.apache.spark.sql.connect.service.SparkConnectServer",
        "--name", "Steam Spark Connect",
        "--master", "local[*]",
        "--driver-memory", args.memory,
    ]
    for key, value in settings.items():
        command += ["--conf", f"{key}={value}"]

    env = {
        **os.environ,
        "SPARK_HOME": str(Path(pyspark.__file__).parent),
        # Selain port Spark Connect, semuanya (termasuk Spark UI) hanya lokal.
        "SPARK_LOCAL_IP": "127.0.0.1",
        "PYSPARK_PYTHON": sys.executable,
        # Lewat environment supaya token tidak terlihat di daftar proses.
        "SPARK_CONNECT_AUTHENTICATE_TOKEN": token,
    }
    try:
        sys.exit(subprocess.run(command, cwd=PROJECT_DIR, env=env).returncode)
    except KeyboardInterrupt:
        print("\nServer dihentikan.")


if __name__ == "__main__":
    main()
